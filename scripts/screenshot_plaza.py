import asyncio
from pathlib import Path
from playwright.async_api import async_playwright

PLAZA_LANDING = "https://flagos-operator-plaza.space.mcode.cn/FlagOS-Home-V41.html"
PLAZA_LIST    = "https://flagos-operator-plaza.space.mcode.cn/FlagOS-Home-V41.html#/plaza"

EN_IMG = Path(r"E:\BAAI\github\KernelGen\docs\en\assets\images")
ZH_IMG = Path(r"E:\BAAI\github\KernelGen\docs\zh\assets\images")
TMP    = Path(r"E:\BAAI\github\KernelGen\scripts\tmp")
TMP.mkdir(exist_ok=True)

async def shot(page, *paths, delay=1.5):
    await asyncio.sleep(delay)
    for p in paths:
        await page.screenshot(path=str(p), full_page=False)
        print(f"  saved {Path(p).name}")

async def dump(page, label):
    text = await page.evaluate("() => document.body.innerText.slice(0,600)")
    btns = await page.evaluate("""() => {
        var out = [];
        for (var e of document.querySelectorAll('a,button,[role=tab],[class*=tab]')) {
            var t = (e.innerText||'').trim().replace(/\\n/g,' ');
            if (t && t.length < 80) out.push(t);
        }
        return [...new Set(out)].slice(0, 40);
    }""")
    print(f"[{label}] URL={page.url}")
    print(f"[{label}] TEXT={text[:300]}")
    print(f"[{label}] BTNS={btns[:20]}")

async def js_click(page, js_expr):
    """Click an element via JS (bypasses CSS-visibility check)."""
    result = await page.evaluate(js_expr)
    print(f"  js_click: {result}")
    return result

async def main():
    async with async_playwright() as pw:
        browser = await pw.chromium.launch(headless=True)
        ctx = await browser.new_context(viewport={"width": 1440, "height": 900})
        page = await ctx.new_page()

        # ── 1. Plaza landing page ──────────────────────────────────────────
        print("1. Plaza landing")
        await page.goto(PLAZA_LANDING, wait_until="networkidle", timeout=30000)
        await asyncio.sleep(4)
        await dump(page, "landing")
        await shot(page,
            EN_IMG / "operator-map-overview-en.png",
            ZH_IMG / "operator-map-overview-zh.png",
            TMP / "01_landing.png")

        # ── 2. Navigate to #/plaza ─────────────────────────────────────────
        print("\n2. Click 查看算子库 → #/plaza")
        # "查看算子库" is the CTA on the landing; it IS visible.
        clicked_nav = False
        for label in ["查看算子库", "查看算子广场", "进入算子库"]:
            try:
                await page.locator(f"text={label}").first.click(timeout=5000)
                await asyncio.sleep(4)
                print(f"  clicked: {label!r}")
                clicked_nav = True
                break
            except Exception as e:
                print(f"  skip {label!r}: {e}")
        if not clicked_nav:
            print("  fallback: direct goto #/plaza")
            await page.goto(PLAZA_LIST, wait_until="networkidle", timeout=30000)
            await asyncio.sleep(4)

        # The SPA keeps both the landing and plaza sections in the DOM.
        # After clicking, the scroll position may still be 0 (at the landing).
        # Scroll down to bring the plaza section (tabs + cards) into the viewport.
        scroll_y = await page.evaluate("() => window.scrollY")
        print(f"  scrollY={scroll_y}")
        # The plaza #/plaza route hides #home and shows #detail (top:72).
        # scrollTo(0,0) puts the tab bar (#bar15 at y=72) at the top of the viewport.
        # No special scrolling needed — just reset to top.
        await page.evaluate("() => window.scrollTo(0, 0)")
        await asyncio.sleep(1)
        await dump(page, "plaza_list")

        # ── 3. Screenshot library cards — 全部 tab ────────────────────────
        print("\n3. Library cards (全部 tab)")
        await shot(page,
            EN_IMG / "operator-map-list-en.png",
            ZH_IMG / "operator-map-list-zh.png",
            TMP / "02_list_all.png")

        # ── 4. Click 训练与推理 tab (force=True) ───────────────────────────
        print("\n4. Filter: 训练与推理")
        # Tabs are <A> elements inside #bar15, all visible at top:96.
        # Target them directly by their parent container.
        try:
            await page.locator("#bar15 a", has_text="训练与推理").first.click(timeout=5000)
            print("  clicked #bar15 a:训练与推理")
        except Exception as e:
            print(f"  #bar15 click failed; JS fallback: {e}")
            await js_click(page, """
                () => {
                    var bar = document.getElementById('bar15');
                    if (!bar) return 'bar15 not found';
                    var links = Array.from(bar.querySelectorAll('a'));
                    var el = links.find(a => a.textContent.includes('\u8bad\u7ec3\u4e0e\u63a8\u7406'));
                    if (el) { el.click(); return 'clicked: ' + el.textContent.trim(); }
                    return 'not found';
                }
            """)
        await asyncio.sleep(4)
        await shot(page,
            EN_IMG / "operator-map-filter-en.png",
            ZH_IMG / "operator-map-filter-zh.png",
            TMP / "03_filter.png")

        # ── 5. Back to 全部 (force) ────────────────────────────────────────
        print("\n5. Back to 全部")
        try:
            # Use a specific selector to avoid matching unrelated "全部" buttons
            tab_all = page.locator("p,span,li,button").filter(has_text="全部").first
            await tab_all.click(force=True, timeout=4000)
            print("  clicked 全部 (force)")
        except Exception as e:
            print(f"  force failed; JS fallback: {e}")
            await js_click(page, """
                () => {
                    // target the tab element that has text starting with '全部' + a digit
                    const el = Array.from(document.querySelectorAll('p,span,li,button'))
                        .find(e => /^全部\s*\d+/.test(e.textContent.trim()));
                    if (el) { el.click(); return 'JS clicked: ' + el.textContent.trim().slice(0,20); }
                    return 'not found';
                }
            """)
        await asyncio.sleep(2)

        # ── 6. Click FlagGems card ─────────────────────────────────────────
        print("\n6. FlagGems card → detail page")
        # First try Playwright force-click on the h3
        clicked_detail = False
        try:
            await page.locator("h3", has_text="FlagGems").first.click(force=True, timeout=5000)
            print("  clicked FlagGems h3 (force)")
            clicked_detail = True
        except Exception as e:
            print(f"  h3 force failed: {e}")

        if not clicked_detail:
            await js_click(page, """
                () => {
                    const h3 = Array.from(document.querySelectorAll('h3'))
                        .find(h => h.textContent.trim() === 'FlagGems');
                    if (!h3) return 'h3 not found';
                    // walk up to find pointer-cursor ancestor (the card)
                    let el = h3;
                    for (let i = 0; i < 8; i++) {
                        if (!el.parentElement) break;
                        el = el.parentElement;
                        const cur = getComputedStyle(el).cursor;
                        if (cur === 'pointer') {
                            el.click();
                            return 'JS clicked card depth=' + i + ' cls=' + el.className.slice(0,50);
                        }
                    }
                    h3.click();
                    return 'JS clicked h3 directly';
                }
            """)

        await asyncio.sleep(4)
        await dump(page, "flaggems_detail")
        await shot(page,
            EN_IMG / "operator-map-list-detail-en.png",
            ZH_IMG / "operator-map-list-detail-zh.png",
            TMP / "04_detail.png")

        await browser.close()
        print("\nDone.")

asyncio.run(main())
