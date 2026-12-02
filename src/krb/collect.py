"""Collect the benchmark's source PDFs into data/pdf/{doc_id}.pdf.

The allganize dataset only records *where* each document came from. Some URLs
are direct PDF links, but most point at a government board article (or even a
list page) whose attachment has to be found first. So each row goes through:

    1. data/manual/       a file a human dropped in ({doc_id}.pdf or the original name)
    2. site resolver      turns the row URL into a direct file request
    3. web.archive.org    the Wayback snapshot of the row URL (dead links)

Every candidate file is validated (starts with %PDF, opens in PyMuPDF, page count
vs. the dataset). A page-count mismatch is kept but flagged, because the
benchmark's ground truth refers to page numbers.

Downloaded files are untrusted: they are only ever parsed by PyMuPDF.

    uv run python -m krb.collect
"""

from __future__ import annotations

import csv
import hashlib
import re
import shutil
import time
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import Callable
from urllib.parse import parse_qs, unquote, urlencode, urljoin, urlsplit

import pymupdf
import requests
from bs4 import BeautifulSoup

from krb.paths import DATA, MANUAL_DIR, PDF_DIR

DOCUMENTS_CSV = DATA / "documents.csv"
QUESTIONS_CSV = DATA / "questions.csv"
MANIFEST_CSV = DATA / "manifest.csv"
MANIFEST_FIELDS = [
    "doc_id", "domain", "status", "source", "resolved_url",
    "expected_pages", "actual_pages", "sha256", "note",
]

USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
DELAY_S = 1.0  # pause before every request
TIMEOUT_S = (15, 90)  # (connect, read)
MAX_RETRIES = 2  # extra attempts after the first one
RETRY_WAIT_S = 10.0  # x attempt number, before a retry

# Text used to pick the right attachment when the file name alone is ambiguous
# (several similar attachments on one page, or an attachment named differently
# from the dataset's file_name).
MATCH_HINTS = {
    "public-02": "2024 교육부 보도자료 PDF",
    "public-12": "2024 교육부 주요정책 추진계획 PDF",
    "public-07": "2024 업무계획",
}


# --------------------------------------------------------------------------
# HTTP


class FetchError(Exception):
    pass


@dataclass
class Target:
    """A concrete file request produced by a resolver."""

    url: str
    method: str = "GET"
    data: bytes | None = None
    headers: dict[str, str] = field(default_factory=dict)
    note: str = ""


class Fetcher:
    """A polite, sequential HTTP client: one request at a time, a pause before
    each, a browser-like User-Agent, timeouts and a couple of retries."""

    def __init__(self) -> None:
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": USER_AGENT,
            "Accept": "text/html,application/xhtml+xml,application/pdf,*/*;q=0.8",
            "Accept-Language": "ko-KR,ko;q=0.9,en;q=0.8",
        })

    def request(self, method: str, url: str, **kw) -> requests.Response:
        last: Exception | None = None
        wait = DELAY_S
        for attempt in range(MAX_RETRIES + 1):
            time.sleep(wait)
            wait = RETRY_WAIT_S * (attempt + 1)
            try:
                resp = self.session.request(method, url, timeout=TIMEOUT_S, **kw)
            except requests.RequestException as e:
                last = e
                self.session.close()  # drop pooled connections; the next try reconnects
                continue
            if resp.status_code == 429 or resp.status_code >= 500:  # rate-limited / server hiccup
                last = FetchError(f"HTTP {resp.status_code}")
                continue
            if resp.status_code >= 400:
                raise FetchError(f"HTTP {resp.status_code} for {url}")
            return resp
        raise FetchError(f"{type(last).__name__}: {last} for {url}")

    def page(self, url: str, **kw) -> tuple[str, str]:
        """GET an HTML page; return (decoded html, final url after redirects)."""
        resp = self.request("GET", url, **kw)
        return decode_html(resp), resp.url

    def file(self, target: Target) -> bytes:
        resp = self.request(target.method, target.url, data=target.data, headers=target.headers)
        return resp.content


def decode_html(resp: requests.Response) -> str:
    """Decode with the declared charset (header, then <meta>), e.g. EUC-KR on scourt."""
    charset = None
    ctype = resp.headers.get("content-type", "")
    if "charset=" in ctype:
        charset = ctype.split("charset=")[-1].split(";")[0].strip()
    if not charset:
        m = re.search(rb'charset=["\']?([\w-]+)', resp.content[:4096], re.I)
        charset = m.group(1).decode() if m else resp.apparent_encoding
    if charset.lower() in ("euc-kr", "ks_c_5601-1987"):
        charset = "cp949"  # superset of EUC-KR, as browsers do
    return resp.content.decode(charset or "utf-8", errors="replace")


# --------------------------------------------------------------------------
# Attachment matching


GENERIC_WORDS = re.compile(
    r"다운로드|내려받기|바로보기|미리보기|뷰어|새\s*창(\s*열림)?|파일|첨부|자료열기|download", re.I
)
NON_PDF_EXT = re.compile(r"(?i)(\.|\b)(hwpx?|xlsx?|zip|docx?|pptx?)\b")


def normalize(text: str) -> str:
    """Comparable form of a title/file name: NFKC, no extension/punctuation/spaces."""
    text = unicodedata.normalize("NFKC", unquote(text)).lower()
    text = re.sub(r"\.pdf\b", "", text)
    return re.sub(r"[\W_]+", "", text)


def similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, normalize(a), normalize(b)).ratio()


@dataclass
class Link:
    url: str
    labels: list[str]  # every piece of text naming this link on the page

    @property
    def label(self) -> str:
        return " | ".join(self.labels)

    def score(self, want: str) -> float:
        return max((similarity(want, text) for text in self.labels), default=0.0)


def attachment_links(html: str, base_url: str, href_pattern: str) -> list[Link]:
    """All links whose href matches `href_pattern`, labelled with the text a human
    would read next to them (link text, title attribute, or the table row)."""
    soup = BeautifulSoup(html, "html.parser")
    labels: dict[str, dict[str, None]] = {}  # url -> ordered set of labels
    for a in soup.find_all("a", href=True):
        href = a["href"]
        if not re.search(href_pattern, href):
            continue
        url = urljoin(base_url, re.sub(r";jsessionid=[^?#]*", "", href))
        texts = [a.get_text(" ", strip=True), a.get("title", "")]
        texts = [GENERIC_WORDS.sub(" ", t) for t in texts]
        if not any(t.strip() for t in texts):  # a bare "download" button: use its table row
            row = a.find_parent(["tr", "li"])
            texts = [GENERIC_WORDS.sub(" ", row.get_text(" ", strip=True))] if row else []
        # The same file is often linked 2-3 times (name, download button, mobile view).
        for t in texts:
            if t := " ".join(t.split()):
                labels.setdefault(url, {})[t] = None
    return [Link(url, list(texts)) for url, texts in labels.items()]


def pick_link(links: list[Link], want: str, min_score: float = 0.5) -> Link:
    """The PDF attachment whose label best matches `want`."""
    pdfs = [ln for ln in links if not (NON_PDF_EXT.search(ln.label) and "pdf" not in ln.label.lower())]
    if len(pdfs) == 1:
        return pdfs[0]
    if not pdfs:
        raise FetchError("no PDF attachment link on the page")
    scored = sorted(pdfs, key=lambda ln: ln.score(want), reverse=True)
    best = scored[0]
    if best.score(want) < min_score:
        options = "; ".join(ln.label for ln in scored[:5])
        raise FetchError(f"no attachment matches {want!r} (saw: {options})")
    return best


def wanted_name(doc: dict) -> str:
    return MATCH_HINTS.get(doc["doc_id"], Path(doc["file_name"]).stem)


def shorter_queries(title: str, min_words: int = 2):
    """'a b c d' -> 'a b c d', 'b c d', 'c d': site searches are exact-phrase,
    and dataset file names often carry a prefix the article title lacks."""
    words = title.split()
    for i in range(0, max(1, len(words) - min_words + 1)):
        yield " ".join(words[i:])


# --------------------------------------------------------------------------
# Site resolvers: (fetcher, doc row) -> Target


def search_board(fetcher: Fetcher, title: str, search_url: Callable[[str], str], href_pattern: str) -> Link:
    """Run a site's title search with ever shorter queries; return the best hit."""
    for query in shorter_queries(title):
        html, list_url = fetcher.page(search_url(query))
        hits = attachment_links(html, list_url, href_pattern)
        if hits:
            best = max(hits, key=lambda ln: ln.score(title))
            if best.score(title) >= 0.5:
                return best
    raise FetchError(f"site search found nothing for {title!r}")


Resolver = Callable[[Fetcher, dict], Target]


def board_article(href_pattern: str, rewrite: Callable[[str], str] = lambda u: u) -> Resolver:
    """Article page with an attachment list; pick the attachment by name."""

    def resolve(fetcher: Fetcher, doc: dict) -> Target:
        html, page_url = fetcher.page(rewrite(doc["url"]))
        link = pick_link(attachment_links(html, page_url, href_pattern), wanted_name(doc))
        return Target(link.url, headers={"Referer": page_url}, note=f"attachment: {link.label}")

    return resolve


def kif_viewer(fetcher: Fetcher, doc: dict) -> Target:
    """KIF's flexer viewer page has a download button pointing at kif.re.kr."""
    html, page_url = fetcher.page(doc["url"])
    m = re.search(r"btn_download[^>]*location\.href='([^']+)'", html)
    if m:
        return Target(m.group(1).replace("&amp;", "&"), headers={"Referer": page_url})
    q = {k: v[0] for k, v in parse_qs(urlsplit(doc["url"]).query).items()}
    params = {"mid": q["mid"], "vid": 0, "cno": q["cno"], "fcd": q["fk"], "ft": q["ft"]}
    return Target("https://www.kif.re.kr/kif4/publication/viewer?" + urlencode(params))


def scourt_article(fetcher: Fetcher, doc: dict) -> Target:
    """Court boards: links are usually javascript:download(file, name), which POSTs a
    hidden form (EUC-KR) to file.scourt.go.kr. The attachment is named after the
    case number, not the post title, so we take the post's PDF attachment."""
    html, page_url = fetcher.page(doc["url"])
    # Some posts (mostly the patent court) link the file directly instead.
    if links := attachment_links(html, page_url, r"file\.scourt\.go\.kr/.+\.pdf$"):
        return Target(links[0].url, headers={"Referer": page_url}, note=f"attachment: {links[0].label}")
    files = re.findall(r"download\('([^']+)'\s*,\s*'([^']+)'\)", html)
    files = [(f, name) for f, name in files if f.lower().endswith(".pdf")]
    if not files:
        raise FetchError("no PDF attachment on the court post")
    file_id, name = files[0]
    action = re.search(r'form\.action\s*=\s*"([^"]*AttachDownload)"', html)
    path = re.search(r"form\.path\.value\s*=\s*'([^']*)'", html)
    if not (action and path):
        raise FetchError("download form not found in page JS")
    body = urlencode({"file": file_id, "path": path.group(1), "downFile": name}, encoding="cp949")
    return Target(
        action.group(1),
        method="POST",
        data=body.encode("ascii"),
        headers={"Content-Type": "application/x-www-form-urlencoded", "Referer": page_url},
        note=f"attachment: {name}",
    )


def fsc_press_release(fetcher: Fetcher, doc: dict) -> Target:
    """FSC rows point at the press-release *list*. Search the list by title,
    open the matching article and pick the attachment by file name."""
    stem = Path(doc["file_name"]).stem
    title = re.sub(r"^\d{6}\s*(\(보도자료\))?|\[별첨\]", "", stem).strip()
    search = lambda q: "https://www.fsc.go.kr/no010101?" + urlencode({"srchKey": "sj", "srchText": q})
    article = search_board(fetcher, title, search, r"/no010101/\d+")
    article_url = article.url.split("?")[0]
    html, page_url = fetcher.page(article_url)
    link = pick_link(attachment_links(html, page_url, r"/comm/getFile"), stem)
    return Target(link.url, headers={"Referer": page_url}, note=f"article {article_url}; attachment: {link.label}")


def mpm_case(fetcher: Fetcher, doc: dict) -> Target:
    """MPM moved its compensation-case board; the dataset's cntId now opens a
    different post. Search the current board by title instead."""
    board = "bbs_0000000000000146"
    params = {"boardId": board, "mode": "list", "searchCondition": "title"}
    search = lambda q: (
        "https://www.mpm.go.kr/mpm/info/compens/compensBoard/?" + urlencode({**params, "searchKeyword": q})
    )
    post = search_board(fetcher, Path(doc["file_name"]).stem, search, rf"boardId={board}&mode=view&cntId=\d+")
    html, page_url = fetcher.page(post.url)
    m = re.search(r"Jnit_boardDownload\('([^']+)'", html)
    if not m:
        raise FetchError("no attachment on the MPM post")
    return Target(urljoin(page_url, m.group(1)), headers={"Referer": page_url}, note=f"post {post.url}")


def direct(fetcher: Fetcher, doc: dict) -> Target:
    return Target(doc["url"])


# Keyed by host suffix; the first matching suffix wins.
RESOLVERS: dict[str, Resolver] = {
    "bok.or.kr": board_article(r"/fileSrc/portal/.+\.pdf$"),
    "kofia.or.kr": board_article(r"down\.do\?"),
    "mofa.go.kr": board_article(r"down\.do\?"),
    "moef.go.kr": board_article(r"/cmm/fms/FileDown\.do"),
    "moe.go.kr": board_article(r"/boardCnts/fileDown\.do"),
    "mois.go.kr": board_article(r"/cmm/fms/FileDown\.do"),
    "mss.go.kr": board_article(r"/cmm/fms/FileDown\.do"),
    "molit.go.kr": board_article(r"DownloadMltm2\.jsp"),
    "mafra.go.kr": board_article(r"/download\.do$"),
    # WelCon moved this report from /info/trend/ to /info/report/ (same id).
    "welcon.kocca.kr": board_article(r"FileDown\.do", rewrite=lambda u: u.replace("/info/trend/", "/info/report/")),
    "vwserver.kif.re.kr": kif_viewer,
    "scourt.go.kr": scourt_article,
    "fsc.go.kr": fsc_press_release,
    "mpm.go.kr": mpm_case,
}


def resolver_for(url: str) -> tuple[str, Resolver]:
    host = urlsplit(url).hostname or ""
    for suffix, resolver in RESOLVERS.items():
        if host == suffix or host.endswith("." + suffix):
            return suffix, resolver
    return "direct", direct


def wayback(fetcher: Fetcher, doc: dict) -> Target:
    """Raw bytes (`id_`) of the largest successful Wayback capture of the row URL.
    Largest, because some captures of big PDFs were cut off at 1 MB."""
    params = {"url": doc["url"], "output": "json", "fl": "timestamp,original,length", "filter": "statuscode:200"}
    resp = fetcher.request("GET", "https://web.archive.org/cdx/search/cdx", params=params)
    captures = resp.json()[1:] if resp.text.strip() else []  # first row is the header
    if not captures:
        raise FetchError("no Wayback snapshot")
    timestamp, original, _ = max(captures, key=lambda c: int(c[2]))
    return Target(f"https://web.archive.org/web/{timestamp}id_/{original}", note=f"Wayback capture {timestamp}")


# --------------------------------------------------------------------------
# Validation


@dataclass
class Checked:
    pages: int | None
    sha256: str
    error: str = ""


def check_pdf(data: bytes) -> Checked:
    digest = hashlib.sha256(data).hexdigest()
    if not data.startswith(b"%PDF"):
        kind = "HTML" if b"<html" in data[:2048].lower() else repr(data[:8])
        return Checked(None, digest, f"not a PDF ({kind}, {len(data)} bytes)")
    try:
        with pymupdf.open(stream=data, filetype="pdf") as pdf:
            pages = pdf.page_count
    except Exception as e:  # corrupt file
        return Checked(None, digest, f"PyMuPDF cannot open it: {e}")
    if pages == 0:
        return Checked(None, digest, f"PDF has no readable pages (truncated? {len(data)} bytes)")
    return Checked(pages, digest)


def expected_pages(doc: dict) -> int | None:
    return int(doc["pages"]) if doc["pages"] else None


def pages_match(doc: dict, pages: int | None) -> bool:
    return expected_pages(doc) is None or pages == expected_pages(doc)


# --------------------------------------------------------------------------
# Per-document collection


def manual_file(doc: dict) -> Path | None:
    """data/manual/{doc_id}.pdf or the original file name (NFC/NFD-insensitive,
    since macOS may store Korean file names decomposed)."""
    if not MANUAL_DIR.exists():
        return None
    wanted = {f"{doc['doc_id']}.pdf", unicodedata.normalize("NFC", doc["file_name"])}
    for path in sorted(MANUAL_DIR.iterdir()):
        if unicodedata.normalize("NFC", path.name) in wanted:
            return path
    return None


def save(path: Path, data: bytes) -> None:
    tmp = path.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.replace(path)


def collect_one(fetcher: Fetcher, doc: dict, previous: dict) -> dict:
    out = PDF_DIR / f"{doc['doc_id']}.pdf"
    row = {
        "doc_id": doc["doc_id"], "domain": doc["domain"], "status": "missing", "source": "",
        "resolved_url": "", "expected_pages": doc["pages"], "actual_pages": "", "sha256": "", "note": "",
    }

    def finish(checked: Checked, source: str, url: str, note: str) -> dict:
        ok = pages_match(doc, checked.pages)
        if expected_pages(doc) is None:
            note = "; ".join(filter(None, [note, "no expected page count"]))
        row.update(
            status="ok" if ok else "page_mismatch", source=source, resolved_url=url,
            actual_pages=checked.pages, sha256=checked.sha256, note=note,
        )
        return row

    # Already collected on an earlier run: re-validate, keep its provenance.
    if out.exists():
        checked = check_pdf(out.read_bytes())
        if not checked.error:
            prev = previous.get(doc["doc_id"], {})
            return finish(checked, prev.get("source", "existing"), prev.get("resolved_url", ""), prev.get("note", ""))
        out.unlink()  # a broken leftover; collect again

    # A file dropped in by hand wins over downloading.
    if path := manual_file(doc):
        data = path.read_bytes()
        checked = check_pdf(data)
        if checked.error:
            row["note"] = f"manual file {path.name}: {checked.error}"
            return row
        save(out, data)
        return finish(checked, "manual", "", f"from data/manual/{path.name}")

    # Site resolver, then the Wayback snapshot. Keep the first PDF whose page
    # count matches; settle for a mismatching one only if nothing better turns up.
    site, resolver = resolver_for(doc["url"])
    errors: list[str] = []
    fallback: tuple[bytes, Checked, str, str, str] | None = None
    for source, strategy in [(site, resolver), ("archive", wayback)]:
        try:
            target = strategy(fetcher, doc)
            data = fetcher.file(target)
        except (FetchError, requests.RequestException, KeyError, ValueError) as e:
            errors.append(f"{source}: {e}")
            continue
        checked = check_pdf(data)
        if checked.error:
            errors.append(f"{source}: {checked.error}")
            continue
        if pages_match(doc, checked.pages):
            save(out, data)
            return finish(checked, source, target.url, target.note)
        errors.append(f"{source}: {checked.pages} pages, expected {doc['pages']}")
        fallback = fallback or (data, checked, source, target.url, target.note)

    if fallback:
        data, checked, source, url, note = fallback
        save(out, data)
        return finish(checked, source, url, "; ".join(filter(None, [note, *errors])))
    row["note"] = " | ".join(errors)
    return row


# --------------------------------------------------------------------------
# Main


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def print_summary(rows: list[dict], docs: dict[str, dict]) -> None:
    print("\n== per domain")
    domains = sorted({r["domain"] for r in rows})
    print(f"{'domain':<10} {'ok':>4} {'mismatch':>9} {'missing':>8}")
    for d in domains:
        c = Counter(r["status"] for r in rows if r["domain"] == d)
        print(f"{d:<10} {c['ok']:>4} {c['page_mismatch']:>9} {c['missing']:>8}")
    c = Counter(r["status"] for r in rows)
    print(f"{'total':<10} {c['ok']:>4} {c['page_mismatch']:>9} {c['missing']:>8}")

    questions = read_csv(QUESTIONS_CSV)
    if questions:
        status = {r["doc_id"]: r["status"] for r in rows}
        qc = Counter(status.get(q["doc_id"], "missing") for q in questions)
        print(f"\nquestions: {qc['ok']}/{len(questions)} on ok docs, {qc['page_mismatch']} on page_mismatch docs")

    mismatched = [r for r in rows if r["status"] == "page_mismatch"]
    if mismatched:
        print("\n== page count mismatch (kept, but page-level ground truth may be off)")
        for r in mismatched:
            print(f"  {r['doc_id']}: {r['actual_pages']} pages, expected {r['expected_pages']} ({r['source']})")

    missing = [r for r in rows if r["status"] == "missing"]
    if missing:
        print(f"\n== missing: download by hand into {MANUAL_DIR.relative_to(DATA.parent)}/ "
              "as {doc_id}.pdf or the original file name, then re-run")
        for r in missing:
            doc = docs[r["doc_id"]]
            print(f"  {r['doc_id']}  {doc['file_name']}\n      {doc['url']}")


def main() -> None:
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    MANUAL_DIR.mkdir(parents=True, exist_ok=True)
    docs = {d["doc_id"]: d for d in read_csv(DOCUMENTS_CSV)}
    previous = {r["doc_id"]: r for r in read_csv(MANIFEST_CSV)}

    fetcher = Fetcher()
    rows: dict[str, dict] = {}
    for i, doc in enumerate(docs.values(), 1):
        row = rows[doc["doc_id"]] = collect_one(fetcher, doc, previous)
        pages = f"{row['actual_pages']}/{row['expected_pages'] or '?'}p" if row["actual_pages"] != "" else ""
        print(f"[{i:>2}/{len(docs)}] {row['doc_id']:<12} {row['status']:<13} {row['source']:<12} {pages}", flush=True)
        # Checkpoint after every document; rows not yet revisited keep their old entry.
        write_manifest([rows.get(d, previous.get(d)) for d in docs if d in rows or d in previous])

    print_summary(list(rows.values()), docs)


def write_manifest(rows: list[dict]) -> None:
    with MANIFEST_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
