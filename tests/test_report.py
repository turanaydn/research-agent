from __future__ import annotations

from datetime import date

from research_agent.report import build_report, renumber_citations, save_report, slugify
from research_agent.tools.state import Source


def src(n: int, title: str = "") -> Source:
    return Source(
        number=n,
        url=f"https://example.com/{n}",
        title=title or f"Title {n}",
        text="x",
        accessed="2026-01-02",
    )


SOURCES = [src(1), src(2), src(3)]


def test_renumbers_by_first_appearance_and_drops_uncited() -> None:
    body = "Claim A [3]. Claim B [1]. Claim C [3]."
    text, used = renumber_citations(body, SOURCES)
    assert text == "Claim A [1]. Claim B [2]. Claim C [1]."
    assert [s.number for s in used] == [3, 1]  # source 2 was never cited


def test_grouped_citations_are_mapped() -> None:
    text, used = renumber_citations("Both agree [3, 1].", SOURCES)
    assert text == "Both agree [1, 2]."
    assert [s.number for s in used] == [3, 1]


def test_unknown_citations_are_removed() -> None:
    text, used = renumber_citations("Real [1] and invented [9].", SOURCES)
    assert text == "Real [1] and invented."
    assert [s.number for s in used] == [1]


def test_partially_valid_group_keeps_valid_part() -> None:
    text, _ = renumber_citations("Mixed [2, 9].", SOURCES)
    assert text == "Mixed [1]."


def test_no_citations_means_no_sources() -> None:
    text, used = renumber_citations("Nothing cited.", SOURCES)
    assert text == "Nothing cited."
    assert used == []


def test_build_report_appends_numbered_source_list_with_access_date() -> None:
    report = build_report("# T\n\nFact [2].", SOURCES, today=date(2026, 3, 4))
    assert "Fact [1]." in report
    assert "## Sources" in report
    assert "1. Title 2. <https://example.com/2> (accessed: 2026-01-02)" in report
    assert "Title 1" not in report
    assert "2026-03-04" in report


def test_build_report_turkish_labels() -> None:
    report = build_report("# T\n\nİddia [1].", SOURCES, lang="tr")
    assert "## Kaynaklar" in report
    assert "erişim" in report


def test_build_report_notice_and_no_sources() -> None:
    report = build_report("# T", [], notice="Stopped early.")
    assert "> **Note:** Stopped early." in report
    assert "No sources were collected" in report


def test_slugify_handles_turkish_and_symbols() -> None:
    assert slugify("2026'da Güneş Enerjisi Verimliliği!") == "2026-da-gunes-enerjisi-verimliligi"
    assert slugify("???") == "report"
    assert len(slugify("a" * 200)) <= 60


def test_save_report_never_overwrites(tmp_path) -> None:
    day = date(2026, 5, 6)
    first = save_report("one", tmp_path / "out", "My Topic", today=day)
    second = save_report("two", tmp_path / "out", "My Topic", today=day)
    assert first.name == "2026-05-06-my-topic.md"
    assert second.name == "2026-05-06-my-topic-2.md"
    assert first.read_text(encoding="utf-8") == "one"
