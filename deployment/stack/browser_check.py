"""Local end-to-end checks for the disposable testing profile, including demo actions."""

from __future__ import annotations

import argparse
from pathlib import Path

from playwright.sync_api import Page, Route, expect, sync_playwright


def verify(page: Page, origin: str, folder: Path) -> None:
    def capture(name: str) -> None:
        page.evaluate('document.fonts.ready')
        page.wait_for_timeout(450)
        page.screenshot(path=folder / f'{name}.png', full_page=name == 'inspect')
        assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth'), name

    def restrict(route: Route) -> None:
        if route.request.url.startswith(origin + '/'):
            route.continue_()
        else:
            route.abort()

    def no_data_tables() -> None:
        # Lightweight Charts uses its own table for canvas layout.
        expect(page.locator('main tr:not(.chart-wrap tr)')).to_have_count(0)

    def summary_rows(*, blind: bool = False) -> None:
        summary = page.locator('.summary')
        for key in ('state', 'event', 'decision'):
            expect(summary.get_by_test_id(key)).to_be_visible()
            fact = summary.get_by_test_id(key + '-fact')
            if blind:
                expect(fact).to_have_count(0)
            else:
                expect(fact).to_be_visible()

    def forecast_info(*, screenshot: bool = False) -> None:
        details = page.locator('.summary details.forecast-info')
        title = details.locator('summary')
        expect(title).to_have_text('Оценки и пороги')
        expect(details).to_have_js_property('open', False)
        title.click()
        expect(details.locator('.prob').first).to_be_visible()
        expect(details).to_contain_text('joint-1m-p225')
        expect(details).to_contain_text('1 ATR')
        if screenshot:
            capture('decision')
        title.click()
        expect(details).to_have_js_property('open', False)

    errors: list[str] = []
    page.on('pageerror', lambda e: errors.append(str(e)))
    page.on('response', lambda r: errors.append(str(r.status) + ' ' + r.url) if r.status >= 400 else None)
    page.route('**/*', restrict)
    if page.request.get(origin + '/api/meta', max_redirects=0).json().get('profile') != 'testing':
        raise RuntimeError('Only run the interactive check on the testing profile')
    page.goto(origin)
    expect(page.get_by_text('Синтетические свечи', exact=True)).to_be_visible()
    market = page.get_by_role('tab', name='Рынок')
    inspector = page.get_by_role('tab', name='Инспектор')
    analysis = page.get_by_role('tab', name='Анализ ошибок')
    inspect_current = page.get_by_role('button', name='Разобрать прогноз')
    blind = page.get_by_role('button', name='Глазами модели')
    settings_toggle = page.get_by_role('button', name='Настройки', exact=True)
    settings = page.locator('#settings')
    period = settings.get_by_label('Длина периода в минутах')
    end = settings.get_by_label('Конец периода UTC')
    review = page.locator('details.review-panel')
    review_toggle = page.locator('details.review-panel > summary')
    comment = review.get_by_placeholder('Комментарий к прогнозу')

    def show_review() -> None:
        # A new selection can remount the keyed review form and reset its disclosure.
        expect(review_toggle).to_contain_text('Ручная оценка')
        if not review.evaluate('(node) => node.open'):
            review_toggle.click()
        expect(comment).to_be_visible()

    expect(settings_toggle).to_have_attribute('aria-expanded', 'false')
    expect(settings).to_be_hidden()
    expect(inspect_current).to_be_visible()
    no_data_tables()
    summary_rows()
    capture('market')
    forecast_info()
    expect(page.get_by_text('Подтверждение +2м')).to_have_count(0)
    # Verify an actual BUY or SELL marker on the canvas as well as the legend.
    decision_layer = page.get_by_role('button', name='BUY / SELL', exact=True)
    expect(decision_layer).to_have_attribute('aria-pressed', 'false')
    decision_layer.click()
    expect(decision_layer).to_have_attribute('aria-pressed', 'true')
    page.wait_for_function(
        """() => [...document.querySelectorAll('.chart-wrap canvas')].some(canvas => {
        if (!canvas.width || !canvas.height) return false
        const pixels = canvas.getContext('2d').getImageData(0, 0, canvas.width, canvas.height).data
        for (let i = 0; i < pixels.length; i += 4) {
            const rgb = (pixels[i] << 16) | (pixels[i + 1] << 8) | pixels[i + 2]
            if (rgb === 0x9aa7ff || rgb === 0xf3a5f2) return true
        }
        return false
    })""",
        timeout=5000,
    )
    capture('decision-layer')
    decision_layer.click()
    expect(decision_layer).to_have_attribute('aria-pressed', 'false')
    inspect_current.click()
    expect(inspector).to_have_attribute('aria-selected', 'true')
    expect(page.get_by_text('Вклад признаков · SHAP')).to_be_visible()
    summary_rows()
    expect(review).to_have_js_property('open', False)
    capture('inspector')
    expect(page.locator('.clock-info .stats')).to_be_hidden()
    page.locator('.clock-info summary').click()
    expect(page.locator('.clock-info .stats')).to_be_visible()
    page.locator('.clock-info summary').click()
    page.get_by_role('button', name='Состояние', exact=True).click()
    expect(page.locator('.shap:visible')).to_have_count(5)
    page.locator('.shap-detail summary').click()
    expect(page.locator('.shap:visible')).to_have_count(10)
    page.locator('.shap-detail summary').click()
    page.get_by_role('button', name='Перелом', exact=True).click()
    forecast_info(screenshot=True)
    blind.click()
    summary_rows(blind=True)
    expect(review).to_have_count(0)
    blind.click()
    summary_rows()
    market.click()
    settings_toggle.click()
    expect(settings_toggle).to_have_attribute('aria-expanded', 'true')
    period.select_option('60')
    end.fill('2026-10-22T02:25')
    expect(page.locator('.summary > .line')).to_contain_text('02:25')
    settings.get_by_title('Сбросить дату').click()
    period.select_option('600')
    expect(inspect_current).to_be_visible()
    settings_toggle.click()
    expect(settings).to_be_hidden()
    page.get_by_title('На одну свечу вперёд').click()
    page.get_by_title('Воспроизвести').click()
    page.wait_for_timeout(1750)
    page.get_by_title('Пауза').click()
    expect(page.get_by_title('Воспроизвести')).to_be_visible()
    page.get_by_text('5м', exact=True).click()
    expect(page.get_by_text('Агрегация')).to_be_visible()
    page.get_by_text('1м', exact=True).first.click()
    settings_toggle.click()
    settings.get_by_text('Сравнить', exact=True).click()
    analysis.click()
    expect(settings_toggle).to_have_attribute('aria-expanded', 'false')
    expect(settings).to_be_hidden()
    expect(page.get_by_text('Матрица ошибок')).to_be_visible()
    no_data_tables()
    expect(page.locator('.matrix button')).to_have_count(0)
    filters = page.locator('.analysis-filter-toggle')
    expect(filters).to_have_attribute('aria-expanded', 'false')
    capture('errors')
    filters.click()
    expect(filters).to_have_attribute('aria-expanded', 'true')
    expect(page.get_by_text('Расхождения версий')).to_be_visible()
    meta = page.request.get(origin + '/api/meta').json()
    params = {'symbol': meta['symbols'][0], 'version': meta['versions'][0], 'limit': 600}
    rows = page.request.get(origin + '/api/series', params=params).json()['rows']
    for task, count, label in [
        (
            'Decision',
            sum(
                1
                for row in rows
                if row['actual_decision'] and row['decision_info']['reason'] != 'expired_horizon'
            ),
            'BUY',
        ),
    ]:
        page.locator('.analysis-tasks').get_by_role('button', name=task, exact=True).click()
        expect(page.get_by_title(f'Факт {label}, прогноз {label}', exact=True)).to_be_visible()
        no_data_tables()
        if filters.get_attribute('aria-expanded') == 'false':
            filters.click()
        expect(filters).to_have_attribute('aria-expanded', 'true')
        expect(page.get_by_text('Расхождения версий')).to_have_count(0)
        assert count > 0
        expect(page.locator('.stats b').last).to_have_text(str(count))
        capture('errors-' + label)
    page.get_by_role('button', name='Состояние', exact=True).click()
    expect(page.get_by_text('macro F1', exact=False)).to_be_visible()
    inspector.click()
    expect(page.get_by_text('Вклад признаков · SHAP')).to_be_visible()
    summary_rows()
    capture('inspect')
    blind.click()
    summary_rows(blind=True)
    expect(page.get_by_role('heading', name='Снимок при получении')).to_be_visible()
    page.get_by_title('Предыдущий прогноз').click()
    expect(page.get_by_role('heading', name='Снимок при получении')).to_be_visible()
    page.get_by_title('Следующий прогноз').click()
    expect(page.get_by_role('heading', name='Снимок при получении')).to_be_visible()
    expect(page.get_by_text('Разметка', exact=True)).to_have_count(0)
    blind.click()
    expect(review).to_have_js_property('open', False)
    show_review()
    page.get_by_role('button', name='Не уверен', exact=True).click()
    draft = f'Локальная проверка · {rows[-1]["ts"]}'
    comment.fill(draft)
    page.get_by_title('Предыдущий прогноз').click()
    show_review()
    expect(comment).not_to_have_value(draft)
    page.get_by_title('Следующий прогноз').click()
    show_review()
    expect(comment).to_have_value(draft)
    expect(page.get_by_text('Черновик', exact=True)).to_be_visible()
    page.get_by_role('button', name='Сохранить', exact=True).click()
    expect(page.get_by_text('Сохранено')).to_be_visible()
    blind.click()
    expect(comment).to_have_count(0)
    blind.click()
    analysis.click()
    expect(page.get_by_text('macro F1', exact=False)).to_be_visible()
    market.click()
    inspector.click()
    expect(review).to_have_js_property('open', False)
    show_review()
    expect(comment).to_have_value(draft)
    market.click()
    page.set_viewport_size({'width': 390, 'height': 850})
    summary_rows()
    capture('mobile')
    settings_toggle.click()
    expect(period).to_be_visible()
    expect(end).to_be_visible()
    capture('mobile-settings')
    inspector.click()
    expect(settings).to_be_hidden()
    expect(page.get_by_text('Вклад признаков · SHAP')).to_be_visible()
    capture('mobile-inspector')
    page.locator('.summary').scroll_into_view_if_needed()
    capture('mobile-summary')
    analysis.click()
    expect(page.get_by_text('Матрица ошибок')).to_be_visible()
    no_data_tables()
    capture('mobile-errors')
    assert not errors, errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--channel', default='chrome')
    args = parser.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel=args.channel, headless=True)
        page = browser.new_page(viewport={'width': 1490, 'height': 964}, locale='ru-RU')
        try:
            verify(page, f'http://127.0.0.1:{args.port}', args.folder)
        finally:
            browser.close()
    print('Browser checks passed')


if __name__ == '__main__':
    main()
