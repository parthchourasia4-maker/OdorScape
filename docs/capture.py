"""Capture high-resolution screenshots of the running Odorscape app for sharing.

Usage (server running on :8000):  python docs/capture.py
Writes PNGs to docs/linkedin/.
"""
from pathlib import Path

from playwright.sync_api import sync_playwright

OUT = Path(__file__).resolve().parent / "linkedin"
OUT.mkdir(exist_ok=True)
URL = "http://localhost:8000"


def predict(page, name):
    page.locator("#examples button", has_text=name).click()
    page.wait_for_function("document.querySelector('#query button').textContent === 'Predict odor' && document.querySelector('#notes li')")
    page.wait_for_timeout(3600)  # let the landing pulse finish and structures render


def main():
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome")
        page = browser.new_page(viewport={"width": 1440, "height": 1000}, device_scale_factor=2)
        page.goto(URL)
        page.wait_for_function("window.initRDKitModule && document.querySelectorAll('.label-row').length > 0")
        page.wait_for_timeout(1500)
        # show the whole side panel instead of a scroll box, for stills
        hide_bar = ".topbar{position:static!important}"
        page.add_style_tag(content=".panel{max-height:none!important;overflow:visible!important}" + hide_bar)

        # 1. Cover: headline, input and the map with a live prediction
        page.fill("#smiles", "")
        predict(page, "Vanillin")
        hero = page.locator(".hero")
        hero.screenshot(path=str(OUT / "1_cover_vanillin.png"))

        # 2. Prediction panel for diacetyl, a held-out test-set molecule
        page.fill("#smiles", "CC(=O)C(C)=O")
        page.click("#query button")
        page.wait_for_function("document.querySelector('#molSmiles').textContent === 'CC(=O)C(C)=O'")
        page.wait_for_timeout(2500)
        page.locator("#panel").screenshot(path=str(OUT / "2_prediction_diacetyl_test_set.png"))

        # 3. Odor map with musk highlighted (fresh page: no live-prediction marker)
        page.reload()
        page.wait_for_function("window.initRDKitModule && document.querySelectorAll('.label-row').length > 0")
        page.add_style_tag(content=hide_bar)
        page.wait_for_timeout(1000)
        page.evaluate("""() => { const i = document.querySelector('#noteSearch'); i.value = 'musk';
                                  i.dispatchEvent(new Event('input')); }""")
        page.wait_for_timeout(500)
        page.locator(".map-wrap").screenshot(path=str(OUT / "3_map_musk.png"))

        # 4. Results: baseline comparison + training curves
        page.locator(".results .grid-2").first.screenshot(path=str(OUT / "4_results.png"))

        # 5. Per-label scores and a ROC curve
        page.fill("#labelSearch", "")
        page.locator(".label-row[data-label='garlic']").click()
        page.locator(".labels-block").screenshot(path=str(OUT / "5_per_label_roc.png"))

        # 6. Method pipeline
        page.locator(".method").screenshot(path=str(OUT / "6_how_it_works.png"))
        browser.close()
    print("\n".join(sorted(str(f) for f in OUT.glob("*.png"))))


if __name__ == "__main__":
    main()
