"""Step 1: TNAU schemes page -> data/schemes.md"""
import html
import re

from bs4 import BeautifulSoup
from playwright.sync_api import sync_playwright

from backend.config import DATA_DIR, MD_FILE, URL

REGIONS = ["Tamil Nadu", "Kerala", "Karnataka", "Central Schemes"]
SKIP = ["Top", "State Level Schemes", "I. Agriculture Schemes", "II. Farm mechanization schemes"]


def clean(text):
    """Many spaces or newlines -> one space, and "&amp;" -> "&"."""
    return " ".join(html.unescape(text).split())


def get_lines():
    """Open the page in a browser and return its content as a list of text lines."""
    # 1a. Playwright opens the page in a real Chromium browser and gives us its HTML
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)  # False = watch the browser open
        page = browser.new_page()
        response = page.goto(URL, wait_until="domcontentloaded", timeout=60000)
        if not response.ok:
            raise SystemExit(f"Could not open {URL}: status code {response.status}")
        page_html = page.content()
        browser.close()

    soup = BeautifulSoup(page_html, "html.parser")

    lines = []
    # 1b. The schemes are in the tables after <h1>. Menu and header are before it.
    for table in soup.find("h1").find_next_siblings("table"):
        # 1c. Newlines inside HTML text mean nothing, but <br>, <p>, <li> end a line
        for text in table.find_all(string=True):
            text.replace_with(re.sub(r"\s+", " ", text))
        for br in table.find_all("br"):
            br.replace_with("\n")
        for tag in table.find_all(["p", "li", "td"]):
            tag.append("\n")

        # 1d. Scheme titles are bold on the page. Mark them with ** to find them later.
        for bold in table.find_all("strong"):
            if re.match(r"\s*\d+\.", bold.get_text()):
                bold.replace_with("\n**" + clean(bold.get_text()) + " ")

        # 1e. One table row -> one line: "cell | cell | cell"
        #     (a row that holds another table is only page layout, so leave it)
        for row in table.find_all("tr"):
            cells = [clean(cell.get_text()) for cell in row.find_all("td")]
            cells = [cell for cell in cells if cell not in ("", ":")]
            short = len(cells) == 1 and len(cells[0]) < 100
            if not row.find("table") and (len(cells) > 1 or short):
                row.replace_with("\n" + " | ".join(cells) + "\n")

        lines += [clean(line) for line in table.get_text().split("\n")]

    return [line for line in lines if line and line not in SKIP]


def to_markdown(lines):
    """Add headings:  ## region   ### scheme name"""
    md = ["# TNAU Paddy Schemes", f"Source: {URL}"]
    region = ""
    for line in lines:
        # Karnataka schemes are table rows:  6. | Pledge Loan Scheme | details
        table_row = re.match(r"[*\d. ]+\| ([^|]+) \| (.+)", line)
        # The other schemes have a bold title:  **4. Seed Village Scheme
        title = re.match(r"\*\*\d+\.\s*(.+)", line)

        if line in REGIONS:
            region = line
            md.append(f"\n## {region}")
        elif table_row and region == "Karnataka":
            md.append(f"\n### {table_row[1]}\n{table_row[2]}")
        elif title:
            name = title[1].replace("Agricult-ural", "Agricultural")  # typo on the page
            md.append(f"\n### {name.rstrip(' .:')}")
        elif line.startswith("Promoting SRI"):  # this scheme has no number or bold title
            md.append(f"\n### {line}")
        else:
            md.append(line)
    return "\n".join(md) + "\n"


def scrape_schemes():
    """Scrape the page and save it as a Markdown file."""
    markdown = to_markdown(get_lines())
    DATA_DIR.mkdir(exist_ok=True)
    with open(MD_FILE, "w", encoding="utf-8") as f:
        f.write(markdown)
