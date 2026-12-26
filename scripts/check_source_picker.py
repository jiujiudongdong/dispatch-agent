"""Check the cross-file source picker against the synthetic local index."""

import argparse

from playwright.sync_api import sync_playwright


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--channel", default="chromium")
    args = parser.parse_args()
    with sync_playwright() as p:
        browser = p.chromium.launch(channel=args.channel, args=["--no-proxy-server"])
        page = browser.new_page()
        errors = []
        requests = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on(
            "request", lambda req: requests.append(req.url) if req.url.endswith("/chat") else None
        )
        page.goto("http://127.0.0.1:8012/")
        page.select_option("#mode", "search")
        parts = ["这段声音为啥比拍手早一点", "为什么拍的静帧在云项目里找不到"]
        page.fill("#question", "？另外，".join(parts) + "？")
        page.click("#ask")
        panel = page.locator("#chooseSources")
        panel.wait_for(timeout=60000)
        apply = panel.locator("button")
        fields = panel.locator("select")
        assert fields.count() == 2 and apply.is_disabled()
        fields.nth(0).select_option(index=1)
        assert apply.is_disabled()
        fields.nth(1).select_option(index=1)
        codes = [field.input_value() for field in fields.all()]
        assert apply.is_enabled()
        apply.click()
        question = page.input_value("#question")
        assert page.input_value("#mode") == "chat"
        assert all(code in question for code in codes)
        assert all(part in question for part in parts)
        assert len(requests) == 1 and not errors, errors
        browser.close()
        print("PASS: both choices required, question editable, no automatic submission")


if __name__ == "__main__":
    main()
