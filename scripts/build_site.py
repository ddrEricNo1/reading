#!/usr/bin/env python3
"""Zero-dependency static site builder for Efficient Pretrain notes & daily reports.

Reads:
  - notes/*.md            -> <out>/notes/<stem>.html
  - notes/cards/<stem>.html (optional visual derivation cards embedded into the note)
  - reports/*.html        -> <out>/reports/<name>.html (with back-to-index top link)
  - assets/site.css       -> <out>/assets/site.css

Generates:
  - <out>/index.html
  - <out>/.nojekyll
"""

from __future__ import annotations

import argparse
import html
import re
import shutil
from datetime import date
from pathlib import Path


THEME_SCRIPT = """<script>
(function(){
  var key = 'ep-theme';
  var saved = localStorage.getItem(key);
  if (saved) document.documentElement.setAttribute('data-theme', saved);
  window.toggleTheme = function() {
    var cur = document.documentElement.getAttribute('data-theme');
    var dark = cur ? cur === 'dark' : window.matchMedia('(prefers-color-scheme: dark)').matches;
    var next = dark ? 'light' : 'dark';
    document.documentElement.setAttribute('data-theme', next);
    localStorage.setItem(key, next);
  };
})();
</script>"""


def inline_md(text: str) -> str:
    """Convert inline markdown (code, links, bold, italic) safely."""
    placeholders: list[str] = []

    def stash(fragment: str) -> str:
        idx = len(placeholders)
        placeholders.append(fragment)
        return f"\x00PH{idx}\x00"

    # 1. Inline code first so contents are never parsed as markdown.
    def repl_code(m: re.Match[str]) -> str:
        return stash(f"<code>{html.escape(m.group(1))}</code>")

    text = re.sub(r"`([^`]+)`", repl_code, text)

    # 2. Escape raw HTML in remaining prose.
    text = html.escape(text)

    # 3. Links [label](url)
    def repl_link(m: re.Match[str]) -> str:
        label, url = m.group(1), m.group(2)
        target = ' target="_blank" rel="noopener"' if url.startswith("http") else ""
        return stash(f'<a href="{url}"{target}>{label}</a>')

    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", repl_link, text)

    # 4. Bold and italic
    text = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<em>\1</em>", text)

    for idx, fragment in enumerate(placeholders):
        text = text.replace(f"\x00PH{idx}\x00", fragment)
    return text


def render_markdown(md_text: str) -> tuple[str, str, str, list[tuple[str, str]]]:
    """Return (title, summary, html_body, h2_toc)."""
    lines = md_text.splitlines()
    out: list[str] = []
    toc: list[tuple[str, str]] = []
    title = ""
    summary = ""
    i = 0
    n = len(lines)
    sec_idx = 0

    def is_table_sep(line: str) -> bool:
        s = line.strip()
        return bool(s) and "|" in s and re.fullmatch(r"[\s|:-]+", s) is not None and "-" in s

    while i < n:
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        # Fenced code block
        if stripped.startswith("```"):
            lang = stripped[3:].strip()
            code_lines: list[str] = []
            i += 1
            while i < n and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            i += 1  # consume closing ```
            label = f'<div class="code-lang">{html.escape(lang)}</div>' if lang else ""
            body = html.escape("\n".join(code_lines))
            out.append(f'<div class="code-block">{label}<pre><code>{body}</code></pre></div>')
            continue

        # Horizontal rule
        if re.fullmatch(r"(-{3,}|\*{3,})", stripped):
            out.append("<hr>")
            i += 1
            continue

        # Headings
        hm = re.match(r"^(#{1,4})\s+(.*)$", stripped)
        if hm:
            level = len(hm.group(1))
            raw = hm.group(2).strip()
            if level == 1 and not title:
                title = raw
                i += 1
                continue
            if level == 2:
                sec_idx += 1
                hid = f"s{sec_idx}"
                toc.append((hid, raw))
                out.append(f'<h2 id="{hid}">{inline_md(raw)}</h2>')
            else:
                out.append(f"<h{level}>{inline_md(raw)}</h{level}>")
            i += 1
            continue

        # Blockquote
        if stripped.startswith(">"):
            q_lines: list[str] = []
            while i < n and lines[i].strip().startswith(">"):
                q_lines.append(lines[i].strip().lstrip(">").strip())
                i += 1
            q_html = "".join(f"<p>{inline_md(q)}</p>" for q in q_lines if q)
            out.append(f"<blockquote>{q_html}</blockquote>")
            continue

        # Pipe table
        if "|" in stripped and i + 1 < n and is_table_sep(lines[i + 1]):
            def split_row(r: str) -> list[str]:
                r = r.strip().strip("|")
                return [c.strip() for c in r.split("|")]

            headers = split_row(lines[i])
            i += 2
            rows: list[list[str]] = []
            while i < n and "|" in lines[i].strip() and lines[i].strip():
                rows.append(split_row(lines[i]))
                i += 1
            thead = "".join(f"<th>{inline_md(h)}</th>" for h in headers)
            tbody = "".join(
                "<tr>" + "".join(f"<td>{inline_md(c)}</td>" for c in row) + "</tr>"
                for row in rows
            )
            out.append(
                f'<div class="table-wrap"><table><thead><tr>{thead}</tr></thead>'
                f"<tbody>{tbody}</tbody></table></div>"
            )
            continue

        # Lists (unordered / ordered, supporting indented sub-bullets)
        um = re.match(r"^(\s*)[-*]\s+(.*)$", line)
        om = re.match(r"^(\s*)\d+\.\s+(.*)$", line)
        if um or om:
            tag = "ul" if um else "ol"
            base_indent = len((um or om).group(1))
            items: list[str] = []
            while i < n:
                cur = lines[i]
                cur_s = cur.strip()
                if not cur_s:
                    break
                cur_indent = len(cur) - len(cur.lstrip())
                if cur_indent != base_indent:
                    break
                m_top = (
                    re.match(r"^\s*[-*]\s+(.*)$", cur)
                    if tag == "ul"
                    else re.match(r"^\s*\d+\.\s+(.*)$", cur)
                )
                if not m_top:
                    break
                item_html = inline_md(m_top.group(1).strip())
                i += 1
                sub_items: list[str] = []
                while i < n:
                    nxt = lines[i]
                    nxt_s = nxt.strip()
                    if not nxt_s:
                        break
                    nxt_indent = len(nxt) - len(nxt.lstrip())
                    if nxt_indent > base_indent:
                        sm = re.match(r"^\s*[-*]\s+(.*)$", nxt)
                        if sm:
                            sub_items.append(f"<li>{inline_md(sm.group(1).strip())}</li>")
                            i += 1
                            continue
                        if not nxt_s.startswith("```") and not re.match(r"^\s*\d+\.\s+", nxt):
                            item_html += " " + inline_md(nxt_s)
                            i += 1
                            continue
                    break
                if sub_items:
                    item_html += "<ul>" + "".join(sub_items) + "</ul>"
                items.append(f"<li>{item_html}</li>")
            out.append(f"<{tag}>{''.join(items)}</{tag}>")
            continue

        # Paragraph
        p_lines: list[str] = []
        while i < n:
            cur_s = lines[i].strip()
            if (
                not cur_s
                or cur_s.startswith(("#", ">", "```"))
                or re.fullmatch(r"(-{3,}|\*{3,})", cur_s)
                or re.match(r"^([-*]|\d+\.)\s+", cur_s)
                or ("|" in cur_s and i + 1 < n and is_table_sep(lines[i + 1]))
            ):
                break
            p_lines.append(cur_s)
            i += 1
        joined = " ".join(p_lines)
        if not summary and len(joined) >= 24 and not joined.endswith(("：", ":")):
            summary = re.sub(r"[`*]", "", joined)[:140]
        out.append(f"<p>{inline_md(joined)}</p>")

    if not summary and toc:
        summary = " · ".join(h for _, h in toc[:4])[:140]
    return title, summary, "\n".join(out), toc


def page_shell(
    *,
    title: str,
    css_href: str,
    home_href: str,
    body_html: str,
    show_back: bool = True,
) -> str:
    back = f'<a class="nav-pill" href="{home_href}">← 目录</a>' if show_back else ""
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
  <meta name="apple-mobile-web-app-capable" content="yes">
  <meta name="apple-mobile-web-app-title" content="Efficient Pretrain">
  <title>{html.escape(title)}</title>
  <link rel="stylesheet" href="{css_href}">
  {THEME_SCRIPT}
</head>
<body>
  <div class="topbar">
    <div class="topbar-inner">
      <a class="brand" href="{home_href}">Efficient Pretrain</a>
      <div class="topbar-actions">
        {back}
        <button class="theme-btn" type="button" onclick="toggleTheme()">明暗切换</button>
      </div>
    </div>
  </div>
  <main>
{body_html}
  </main>
</body>
</html>
"""


def inject_back_bar(report_html: str) -> str:
    """Add a lightweight back-to-index link inside standalone report HTML files."""
    if 'href="../index.html"' in report_html:
        return report_html
    bar = (
        '<div style="max-width:860px;margin:0 auto;padding:12px 32px 0;font-size:13px;">'
        '<a href="../index.html" style="color:#006f68;font-weight:650;text-decoration:none;">'
        "← 返回 Efficient Pretrain 书架</a></div>"
    )
    return re.sub(r"(<body[^>]*>)", r"\1" + bar, report_html, count=1)


def extract_report_meta(html_text: str, stem: str) -> tuple[str, str]:
    m_title = re.search(r"<title>(.*?)</title>", html_text, flags=re.S)
    title = html.unescape(m_title.group(1)).strip() if m_title else f"高效架构日报 · {stem}"
    m_p = re.search(r"<p>(.*?)</p>", html_text, flags=re.S)
    desc = ""
    if m_p:
        desc = re.sub(r"<[^>]+>", "", m_p.group(1)).strip()
        desc = re.sub(r"\s+", " ", desc)[:140]
    return title, desc


def build(src_root: Path, out_root: Path) -> None:
    notes_dir = src_root / "notes"
    cards_dir = notes_dir / "cards"
    reports_dir = src_root / "reports"
    css_src = src_root / "assets" / "site.css"

    (out_root / "notes").mkdir(parents=True, exist_ok=True)
    (out_root / "reports").mkdir(parents=True, exist_ok=True)
    (out_root / "assets").mkdir(parents=True, exist_ok=True)
    css_dst = out_root / "assets" / "site.css"
    if css_src.resolve() != css_dst.resolve():
        shutil.copy2(css_src, css_dst)
    (out_root / ".nojekyll").write_text("", encoding="utf-8")

    note_entries: list[dict[str, str]] = []
    if notes_dir.exists():
        for md_path in sorted(notes_dir.glob("*.md")):
            raw_md = md_path.read_text(encoding="utf-8")
            title, summary, body, toc = render_markdown(raw_md)
            title = title or md_path.stem
            char_count = len(re.sub(r"\s+", "", raw_md))
            read_min = max(2, round(char_count / 450))

            toc_html = ""
            if toc:
                toc_items = "".join(
                    f'<li><a href="#{hid}">{html.escape(h)}</a></li>' for hid, h in toc
                )
                toc_html = f'<details class="toc" open><summary>目录导航（{len(toc)} 节）</summary><ul>{toc_items}</ul></details>'

            cards_html = ""
            card_file = cards_dir / f"{md_path.stem}.html"
            if card_file.exists():
                cards_html = card_file.read_text(encoding="utf-8")

            article_html = (
                f'<header class="hero">'
                f'<div class="eyebrow">Architecture Note · 约 {read_min} 分钟阅读</div>'
                f"<h1>{html.escape(title)}</h1>"
                f"</header>\n"
                f"{toc_html}\n"
                f"{cards_html}\n"
                f"{body}\n"
                f'<footer><span>Efficient Pretrain · 精读笔记</span>'
                f'<a href="../index.html">← 返回目录</a></footer>'
            )
            full_html = page_shell(
                title=title,
                css_href="../assets/site.css",
                home_href="../index.html",
                body_html=article_html,
                show_back=True,
            )
            out_path = out_root / "notes" / f"{md_path.stem}.html"
            out_path.write_text(full_html, encoding="utf-8")
            note_entries.append(
                {
                    "href": f"notes/{md_path.stem}.html",
                    "slug": md_path.stem,
                    "title": title,
                    "desc": summary,
                    "meta": f"约 {read_min} 分钟",
                }
            )

    report_entries: list[dict[str, str]] = []
    if reports_dir.exists():
        # First, auto-render any reports/*.md that does not have a custom hand-authored HTML.
        md_stems_rendered: set[str] = set()
        for md_path in sorted(reports_dir.glob("*.md"), reverse=True):
            existing_html_path = reports_dir / f"{md_path.stem}.html"
            is_custom_html = (
                existing_html_path.exists()
                and "<!-- generated-from-md -->" not in existing_html_path.read_text(encoding="utf-8")
            )
            if is_custom_html:
                continue
            raw_md = md_path.read_text(encoding="utf-8")
            title, summary, body, toc = render_markdown(raw_md)
            title = title or f"高效架构日报 · {md_path.stem}"
            char_count = len(re.sub(r"\s+", "", raw_md))
            read_min = max(3, round(char_count / 450))
            toc_html = ""
            if toc:
                toc_items = "".join(
                    f'<li><a href="#{hid}">{html.escape(h)}</a></li>' for hid, h in toc
                )
                toc_html = f'<details class="toc" open><summary>本期导航（{len(toc)} 节）</summary><ul>{toc_items}</ul></details>'
            article_html = (
                f'<header class="hero">'
                f'<div class="eyebrow">Daily Research Digest · {html.escape(md_path.stem)} · 约 {read_min} 分钟阅读</div>'
                f"<h1>{html.escape(title)}</h1>"
                f"</header>\n"
                f"{toc_html}\n"
                f"{body}\n"
                f'<footer><span>Efficient Pretrain · 每日论文与工程调研</span>'
                f'<a href="../index.html">← 返回目录</a></footer>'
            )
            full_html = page_shell(
                title=title,
                css_href="../assets/site.css",
                home_href="../index.html",
                body_html=article_html,
                show_back=True,
            ).replace("<!doctype html>\n", "<!doctype html>\n<!-- generated-from-md -->\n", 1)
            out_path = out_root / "reports" / f"{md_path.stem}.html"
            out_path.write_text(full_html, encoding="utf-8")
            md_stems_rendered.add(md_path.stem)
            report_entries.append(
                {
                    "href": f"reports/{md_path.stem}.html",
                    "date": md_path.stem,
                    "title": title,
                    "desc": summary,
                }
            )

        for html_path in sorted(reports_dir.glob("*.html"), reverse=True):
            if html_path.stem in md_stems_rendered:
                continue
            raw_html = html_path.read_text(encoding="utf-8")
            title, desc = extract_report_meta(raw_html, html_path.stem)
            out_path = out_root / "reports" / html_path.name
            out_path.write_text(inject_back_bar(raw_html), encoding="utf-8")
            report_entries.append(
                {
                    "href": f"reports/{html_path.name}",
                    "date": html_path.stem,
                    "title": title,
                    "desc": desc,
                }
            )
        report_entries.sort(key=lambda e: e["date"], reverse=True)

    def render_cards(entries: list[dict[str, str]], tag: str, meta_key: str) -> str:
        if not entries:
            return '<p class="subtitle">暂无条目。</p>'
        parts: list[str] = []
        for e in entries:
            parts.append(
                f'<a class="entry-card" href="{e["href"]}">'
                f'<div class="entry-meta"><span class="tag">{tag}</span><span>{html.escape(e[meta_key])}</span></div>'
                f'<div class="entry-title">{html.escape(e["title"])}</div>'
                f'<p class="entry-desc">{html.escape(e["desc"])}</p>'
                f"</a>"
            )
        return '<div class="card-grid">' + "\n".join(parts) + "</div>"

    index_body = f"""    <header class="hero">
      <div class="eyebrow">Reading Shelf · Mac / iPad / iPhone</div>
      <h1>Efficient Pretrain</h1>
      <p class="subtitle">高效架构精读笔记（SSM / 线性注意力 / 稀疏注意力 / MoE）与每日大厂技术报告调研。支持 Safari「添加到主屏幕」离线风格阅读与自动深色模式。</p>
    </header>

    <div class="section-label">
      <h2>架构精读系列</h2>
      <span class="section-count">{len(note_entries)} 篇</span>
    </div>
    {render_cards(note_entries, "精读笔记", "meta")}

    <div class="section-label">
      <h2>每日论文与工程日报</h2>
      <span class="section-count">{len(report_entries)} 期</span>
    </div>
    {render_cards(report_entries, "每日调研", "date")}

    <footer>
      <span>更新于 {date.today().isoformat()}</span>
      <span>Built by scripts/build_site.py</span>
    </footer>"""

    index_html = page_shell(
        title="Efficient Pretrain · 阅读书架",
        css_href="assets/site.css",
        home_href="index.html",
        body_html=index_body,
        show_back=False,
    )
    (out_root / "index.html").write_text(index_html, encoding="utf-8")
    print(f"Built {len(note_entries)} note(s) and {len(report_entries)} report(s) into {out_root}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Efficient Pretrain static reading site.")
    parser.add_argument("--src", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, default=Path("site"))
    args = parser.parse_args()
    build(args.src.resolve(), args.out.resolve())


if __name__ == "__main__":
    main()
