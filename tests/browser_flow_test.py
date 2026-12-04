"""End-to-end Playwright browser verification adapted for the real PHISHGUARD Flask routes."""

from __future__ import annotations

import os
import sys
import threading
from pathlib import Path

from playwright.sync_api import sync_playwright
from werkzeug.serving import make_server

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app import create_app

SHOTS_DIR = Path("verification/shots")


def main() -> int:
    SHOTS_DIR.mkdir(parents=True, exist_ok=True)
    server = None
    base_url = os.environ.get("PHISHGUARD_BASE_URL")
    if not base_url:
        flask_app = create_app(models_dir="outputs/models")
        server = make_server("127.0.0.1", 0, flask_app)
        base_url = f"http://127.0.0.1:{server.server_port}"
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

    results: list[tuple[str, bool, str]] = []

    def chk(name: str, ok: bool, info: str = "") -> None:
        results.append((name, ok, info))
        print(("PASS " if ok else "FAIL ") + name + (f" {info}" if info else ""))

    launch_channel = os.environ.get("PLAYWRIGHT_CHANNEL")

    try:
        with sync_playwright() as p:
            if launch_channel:
                browser = p.chromium.launch(channel=launch_channel)
            else:
                try:
                    browser = p.chromium.launch()
                except Exception:
                    try:
                        browser = p.chromium.launch(channel="chrome")
                    except Exception:
                        browser = p.chromium.launch(channel="msedge")

            ctx = browser.new_context(viewport={"width": 1280, "height": 800})
            pg = ctx.new_page()

            reqs: list[str] = []
            errs: list[str] = []
            bad_status: list[tuple[int, str]] = []
            pg.on("request", lambda r: reqs.append(r.url))
            pg.on(
                "response",
                lambda r: bad_status.append((r.status, r.url)) if r.status >= 400 else None,
            )
            pg.on("console", lambda m: errs.append(m.text) if m.type == "error" else None)
            pg.on("pageerror", lambda e: errs.append(str(e)))

            # 1. Scanner landing
            pg.goto(f"{base_url}/")
            pg.wait_for_load_state("networkidle")
            pg.screenshot(path=str(SHOTS_DIR / "01_scanner.png"))

            raw_url = "http://192.168.0.58/login/verify?account=1&x=%E2%9C%93  "
            pg.fill("#url", raw_url)
            pg.screenshot(path=str(SHOTS_DIR / "02_scanner_filled.png"))

            # Submit -> /analysis
            pg.click("button:has-text('Check link')")
            pg.wait_for_url("**/analysis")
            pg.wait_for_load_state("networkidle")
            pg.screenshot(path=str(SHOTS_DIR / "03_result_phish.png"), full_page=True)

            vh_text = pg.inner_text("#vh")
            chk("verdict phishing shown", "phishing" in vh_text.lower(), vh_text)
            chk(
                "url shown as plain text, not link",
                pg.locator("#u a").count() == 0
                and pg.locator("a[href^='http://192']").count() == 0
                and pg.locator("#u").text_content() == raw_url,
            )
            chk(
                "no url in cookies or query string",
                "192.168" not in pg.url
                and all("192.168" not in str(c.get("value", "")) for c in ctx.cookies()),
            )

            # Model switching inside /analysis via "View this model"
            pg.locator("form.row-form button:has-text('View this model')").first.click()
            pg.wait_for_load_state("networkidle")
            tag_after_switch = pg.inner_text("#tag")
            chk("switched model on /analysis", "decision tree" in tag_after_switch.lower(), tag_after_switch)

            # Open 22-feature details disclosure and verify count
            pg.click("details summary")
            chk("22 feature values shown in details", pg.locator("#kv div").count() == 22)

            # Return via "Check another link"
            pg.locator("a:has-text('Check another link')").first.click()
            pg.wait_for_url(f"{base_url}/")
            chk("retained via Check another link", pg.input_value("#url") == raw_url)

            # Submit -> Browser back
            pg.click("button:has-text('Check link')")
            pg.wait_for_url("**/analysis")
            pg.go_back()
            pg.wait_for_url(f"{base_url}/")
            chk("retained via browser back", pg.input_value("#url") == raw_url)

            # Submit -> Brand link
            pg.click("button:has-text('Check link')")
            pg.wait_for_url("**/analysis")
            pg.click("a.brand")
            pg.wait_for_url(f"{base_url}/")
            chk("retained via nav/brand link", pg.input_value("#url") == raw_url)

            # Research -> Scanner nav
            pg.goto(f"{base_url}/research")
            pg.wait_for_load_state("networkidle")
            pg.click("nav.nav a:has-text('Scanner')")
            pg.wait_for_url(f"{base_url}/")
            chk("retained after visiting Research", pg.input_value("#url") == raw_url)

            # Reload preserves text
            pg.reload()
            chk("retained after reload", pg.input_value("#url") == raw_url)

            # Validation errors preserve entered text
            pg.fill("#url", "not a link")
            pg.click("button:has-text('Check link')")
            chk(
                "error shown + text kept",
                pg.is_visible("#err") and pg.input_value("#url") == "not a link",
                pg.inner_text("#err"),
            )
            pg.screenshot(path=str(SHOTS_DIR / "04_scanner_error.png"))

            pg.fill("#url", "")
            pg.click("button:has-text('Check link')")
            chk("empty error shown", pg.is_visible("#err"), pg.inner_text("#err"))

            # Clear empties field & sessionStorage across reload
            pg.fill("#url", "example.com")
            pg.click("#clear")
            chk("Clear empties field", pg.input_value("#url") == "")
            pg.reload()
            chk("Clear persists after reload", pg.input_value("#url") == "")

            # All three models on legitimate URL
            for model_key, label in (
                ("decision_tree", "Decision Tree"),
                ("random_forest", "Random Forest"),
                ("xgboost", "XGBoost"),
            ):
                pg.goto(f"{base_url}/")
                pg.fill("#url", "https://www.python.org")
                pg.click(f'label:has(input[value="{model_key}"])')
                pg.click("button:has-text('Check link')")
                pg.wait_for_url("**/analysis")
                pg.wait_for_load_state("networkidle")
                tag = pg.inner_text("#tag")
                vh = pg.inner_text("#vh")
                chk(
                    f"model {model_key} legit result",
                    label.lower() in tag.lower() and "legitimate" in vh.lower(),
                    tag,
                )
            pg.screenshot(path=str(SHOTS_DIR / "05_result_legit.png"), full_page=True)

            # Research page checks
            pg.goto(f"{base_url}/research")
            pg.wait_for_load_state("networkidle")
            pg.screenshot(path=str(SHOTS_DIR / "06_research.png"), full_page=True)
            chk("research table rendered", pg.locator("#mt tbody tr").count() == 6)
            chk("research confusion matrices rendered", pg.locator("#cms table").count() == 3)
            chk("research feature bars rendered", pg.locator("#imp .bar").count() == 8)

            # Keyboard walkthrough on Scanner + submit via Enter
            pg.goto(f"{base_url}/")
            pg.keyboard.press("Tab")  # skip
            pg.keyboard.press("Tab")  # brand
            pg.keyboard.press("Tab")  # nav Scanner
            pg.keyboard.press("Tab")  # nav Research
            pg.keyboard.press("Tab")  # #url input
            focused_id = pg.evaluate("document.activeElement && document.activeElement.id")
            pg.fill("#url", "https://www.python.org")
            pg.press("#url", "Enter")
            pg.wait_for_url("**/analysis")
            pg.keyboard.press("Tab")  # skip
            chk("keyboard navigation + Enter submits", focused_id == "url" and "/analysis" in pg.url)

            ext = [r for r in reqs if not r.startswith(base_url)]
            chk("no external requests", len(ext) == 0, str(ext[:3]))
            chk("no console errors", len(errs) == 0, str(errs[:3]))
            chk("no HTTP error responses", len(bad_status) == 0, str(bad_status[:3]))

            # Mobile 390x844 checks
            mc = browser.new_context(
                viewport={"width": 390, "height": 844},
                device_scale_factor=2,
                is_mobile=True,
            )
            mp = mc.new_page()
            for shot_name, path in (("m1_scanner", "/"), ("m3_research", "/research")):
                mp.goto(f"{base_url}{path}")
                mp.wait_for_load_state("networkidle")
                mp.screenshot(path=str(SHOTS_DIR / f"{shot_name}.png"), full_page=True)
                sw = mp.evaluate("document.documentElement.scrollWidth")
                chk(f"mobile no h-scroll {path}", sw <= 392, str(sw))

            mp.goto(f"{base_url}/")
            mp.fill("#url", "http://192.168.0.58/login/verify?account=1")
            mp.click("button:has-text('Check link')")
            mp.wait_for_url("**/analysis")
            mp.wait_for_load_state("networkidle")
            mp.screenshot(path=str(SHOTS_DIR / "m2_result.png"), full_page=True)
            msw = mp.evaluate("document.documentElement.scrollWidth")
            chk("mobile no h-scroll /analysis", msw <= 392, str(msw))

            # Dark mode check
            dc = browser.new_context(viewport={"width": 1280, "height": 800}, color_scheme="dark")
            dp = dc.new_page()
            dp.goto(f"{base_url}/")
            dp.fill("#url", "http://192.168.0.58/login/verify?account=1")
            dp.click("button:has-text('Check link')")
            dp.wait_for_url("**/analysis")
            dp.wait_for_load_state("networkidle")
            dp.screenshot(path=str(SHOTS_DIR / "07_dark_result.png"), full_page=True)
            chk("dark mode result rendered", "phishing" in dp.inner_text("#vh").lower())

            browser.close()
    finally:
        if server is not None:
            server.shutdown()

    passed = sum(1 for _, ok, _ in results if ok)
    print(f"{passed} / {len(results)} passed")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
