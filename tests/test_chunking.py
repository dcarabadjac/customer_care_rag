import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from chunking import prepare_chunks, write_chunks_jsonl
from pipeline import parse_source

DATA = Path(__file__).resolve().parents[1] / "data"


class ChunkPreparationTests(TestCase):
    def test_sms_text_has_sources_and_respects_character_limit(self):
        document = parse_source(next(DATA.glob("*SMS*.pdf")))
        result = prepare_chunks(document, max_chars=300)
        self.assertTrue(result.chunks)
        for chunk in result.chunks:
            self.assertEqual(chunk.metadata["kind"], "text")
            self.assertEqual(chunk.metadata["source"], document.source)
            self.assertLessEqual(len(chunk.embedding_text), 300)
            self.assertEqual(len(chunk.metadata["pages"]), 1)

    def test_premium_b25_is_one_exportable_chunk_with_condition_and_note(self):
        document = parse_source(next(DATA.glob("*categoria-premium*.pdf")))
        result = prepare_chunks(document)
        chunk, = (chunk for chunk in result.chunks if chunk.metadata.get("code") == "B25")
        self.assertEqual(chunk.metadata["categories"], ["Premium"])
        self.assertEqual(chunk.metadata["pages"], [2, 3])
        self.assertIsNone(chunk.metadata["package"])
        self.assertEqual(len(chunk.metadata["applies_to_packages"]), 4)
        self.assertIn("excepția plăților", chunk.embedding_text)
        self.assertIn("Nota (14)", chunk.embedding_text)
        self.assertEqual(chunk.metadata["notes"][0]["refs"][0]["page"], 3)
        self.assertFalse(any("Achitarea facturilor și alte plăti" in part.embedding_text
                             for part in result.chunks if part.metadata["kind"] == "text"))
        self.assertEqual([part.id for part in result.chunks],
                         [part.id for part in prepare_chunks(document).chunks])
        self.assertEqual(max(Counter(part.id for part in result.chunks).values()), 1)
        with TemporaryDirectory() as folder:
            from parser_core.jsonl import document_to_json, read_parsed_documents

            parsed = Path(folder) / "documents.jsonl"
            parsed.write_text(document_to_json(document) + "\n", encoding="utf-8")
            restored, = read_parsed_documents(parsed)
            self.assertEqual(restored, document)
            self.assertEqual(prepare_chunks(restored), result)

            output = Path(folder) / "chunks.jsonl"
            self.assertEqual(write_chunks_jsonl(result.chunks, output), len(result.chunks))
            with output.open() as stream:
                rows = list(map(json.loads, stream))
            row, = (row for row in rows if row["id"] == chunk.id)
            self.assertEqual(row["metadata"]["value_ref"]["page"], 2)


class TextStrategyTests(TestCase):
    def test_sliding_windows_overlap_and_stay_within_limit(self):
        from chunking.text import text_parts

        windows = list(text_parts("alpha beta gamma delta epsilon zeta", "sliding_window", 17, 7))
        self.assertTrue(all(len(window) <= 17 for window in windows))
        self.assertEqual(windows[0], "alpha beta gamma")
        self.assertTrue(windows[1].startswith("gamma "))
        self.assertTrue(windows[-1].endswith("zeta"))

    def test_sections_respect_numbered_boundaries_and_keep_heading(self):
        from chunking.text import text_parts

        text = "1. Condiții\n" + "Serviciul se activează la solicitare. " * 6 + "\n2. Tarife\nTaxa lunară."
        parts = list(text_parts(text, "section", 60, 0))
        self.assertTrue(all(len(part) <= 60 for part in parts))
        self.assertTrue(all(part.startswith("1. Condiții") for part in parts[:-1]))
        self.assertEqual(parts[-1], "2. Tarife Taxa lunară.")


    def test_sections_span_pages_and_start_at_numbered_headings(self):
        from parser_core.core import DocumentPage, Page
        from parser_core.pipeline import ParsedDocument
        from parser_core.tariffs import NormalizationResult

        source = "sections.pdf"
        pages = (
            DocumentPage(source, Page(1, "1. Condiții\nServiciul se activează")),
            DocumentPage(source, Page(2, "la cererea clientului.\n2. Tarife\nTaxa lunară.")),
        )
        document = ParsedDocument(source, pages, NormalizationResult((), ()))
        chunks = prepare_chunks(document, strategy="section").chunks

        self.assertEqual([chunk.embedding_text for chunk in chunks], [
            "1. Condiții Serviciul se activează la cererea clientului.",
            "2. Tarife Taxa lunară.",
        ])
        self.assertEqual([chunk.metadata["pages"] for chunk in chunks], [[1, 2], [2]])

    def test_section_parts_keep_the_heading_page_when_reused(self):
        from chunking.text import section_page_parts, text_parts

        pages = [(4, "1. Condiții"), (5, "Serviciul se activează la solicitare. " * 6)]
        chunks = list(section_page_parts(pages, 60))
        document_text = "\n".join(text.strip() for _, text in pages)
        self.assertEqual([text for text, _ in chunks], list(text_parts(document_text, "section", 60, 0)))
        self.assertEqual(chunks[0][1], [4])
        self.assertTrue(all(page_numbers == [4, 5] for _, page_numbers in chunks[1:]))

    def test_section_with_parent_keeps_hierarchy_across_pages(self):
        from chunking.text import section_page_parts

        pages = [
            (3, "5. SMS-Notificări\n5.2. Abonarea se efectuează prin următoarele modalități:\n"
                "____________________\n3/7"),
            (4, "5.2.1. La deschiderea contului.\n5.2.2. La reemiterea cardului.\n"
                "5.3. Dezabonarea.\n5.3.1. La sucursală.\n6. Tarife"),
        ]
        chunks = list(section_page_parts(pages, 200, include_parents=True))
        renewal, pages = next((text, refs) for text, refs in chunks if "5.2.2." in text)
        self.assertEqual(renewal, "5. SMS-Notificări\n\n5.2. Abonarea se efectuează "
                         "prin următoarele modalități:\n\n5.2.2. La reemiterea cardului.")
        self.assertEqual(pages, [3, 4])
        cancellation = next(text for text, _ in chunks if "5.3.1." in text)
        self.assertNotIn("5.2.", cancellation)
        self.assertEqual(chunks[-1], ("6. Tarife", [4]))

    def test_section_with_parent_limits_context_when_child_is_split(self):
        from chunking.text import section_page_parts

        chunks = list(section_page_parts([
            (1, "1. Servicii"),
            (2, "1.1.1. " + "Condiția se aplică numai la cerere. " * 12),
        ], 75, include_parents=True))[1:]
        self.assertGreater(len(chunks), 1)
        for text, pages in chunks:
            self.assertTrue(text.startswith("1. Servicii\n\n"))
            self.assertLessEqual(len(text), 75)
            self.assertEqual(pages, [1, 2])

    def test_strategies_keep_tariffs_identical(self):
        document = parse_source(next(DATA.glob("*categoria-premium*.pdf")))
        results = [prepare_chunks(document, strategy=strategy, max_chars=200, overlap_chars=40)
                   for strategy in ("paragraph", "sliding_window", "section", "section_with_parent")]
        fixed = [[chunk for chunk in result.chunks if chunk.metadata["kind"] != "text"] for result in results]
        self.assertEqual(fixed[0], fixed[1])
        self.assertEqual(fixed[0], fixed[2])
        self.assertEqual(fixed[0], fixed[3])
        for result, strategy in zip(results, ("paragraph", "sliding_window", "section", "section_with_parent")):
            self.assertTrue(all(chunk.metadata["strategy"] == strategy
                                for chunk in result.chunks if chunk.metadata["kind"] == "text"))


class ClassificationLabelTests(TestCase):
    def test_standalone_label_is_removed_before_chunking(self):
        document = parse_source(next(DATA.glob("*Premium_Exclusiv.pdf")))
        page = document.pages[15].page
        self.assertNotIn("P-Public", page.text)
        self.assertNotIn("P-Public", page.body_text)
        self.assertIn("NOVA ASSISTANCE", page.body_text)
        chunks = prepare_chunks(document).chunks
        self.assertFalse(any("p-public" in chunk.embedding_text.casefold() for chunk in chunks))

    def test_split_label_is_removed_without_losing_contact_text(self):
        document = parse_source(next(DATA.glob("*SMS*.pdf")))
        page = document.pages[0].page
        self.assertNotIn("P-", page.text.split())
        self.assertNotIn("Public", page.text.split())
        self.assertIn("Republica Moldova", page.text)


class DescriptionOnlyRowTests(TestCase):
    def test_general_a8_keeps_description_and_has_no_package_values(self):
        document = parse_source(next(DATA.glob("*categoria-general*.pdf")))
        grid = document.table_grids[1][0]
        code = next(cell for cell in grid.cells if cell.text == "A8")
        cells = [cell for cell in grid.cells if cell.row <= code.row < cell.row + cell.rowspan]
        self.assertEqual({(cell.column, cell.colspan) for cell in cells}, {(0, 1), (1, 1)})
        self.assertIn("Condițiile de acordare", next(cell for cell in cells if cell.column == 1).text)

        record, = (r for r in document.tariffs.records if r.code == "A8")
        self.assertIsNone(record.package)
        self.assertIsNone(record.value)
        self.assertIsNone(record.value_ref)
        self.assertFalse(any("A8:" in warning for warning in document.tariffs.warnings))

        result = prepare_chunks(document)
        chunk, = (c for c in result.chunks if c.metadata.get("code") == "A8")
        self.assertIsNone(chunk.metadata["value"])
        self.assertIn("Condițiile de acordare", chunk.embedding_text)
        self.assertNotIn("Comision:", chunk.embedding_text)


class SharedCommissionTests(TestCase):
    def test_general_b11_to_b13_share_the_same_commission(self):
        document = parse_source(next(DATA.glob("*categoria-general*.pdf")))
        codes = {"B11", "B12", "B13"}
        records = {record.code: record for record in document.tariffs.records if record.code in codes}
        self.assertEqual(set(records), codes)
        self.assertEqual({record.value for record in records.values()}, {"Gratuit"})
        self.assertEqual(len({record.value_ref for record in records.values()}), 1)
        self.assertFalse(any(f"{code}:" in warning for code in codes for warning in document.tariffs.warnings))

        grid = document.table_grids[1][1]
        shared = [cell for cell in grid.cells if cell.column == 2 and cell.bbox == records["B11"].value_ref.bbox]
        self.assertEqual([(cell.text, cell.rowspan) for cell in shared], [("Gratuit", 3)])

        chunks = [chunk for chunk in prepare_chunks(document).chunks if chunk.metadata.get("code") in codes]
        self.assertEqual({chunk.metadata["code"] for chunk in chunks}, codes)
        self.assertTrue(all(chunk.metadata["value"] == "Gratuit" for chunk in chunks))

    def test_explicit_dash_is_preserved_as_a_separate_value(self):
        from parser_core.core import Cell, Table
        from parser_core.pdf_geometry import recover_fragmented_cells

        table = Table(
            rows=((Cell("Gratuit", (0, 0, 50, 10)),), (Cell("-", (0, 10, 50, 20)),)),
            bbox=(0, 0, 50, 20),
        )
        candidate = Cell("Gratuit\n-", (0, 0, 50, 20))
        self.assertEqual(recover_fragmented_cells(table, [candidate]), table)


class TariffSectionHeadingTests(TestCase):
    def test_premium_heading_survives_the_column_change(self):
        document = parse_source(next(DATA.glob("*categoria-premium*.pdf")))
        grid = document.table_grids[1][0]
        heading, = (cell for cell in grid.cells if cell.text.startswith("Condițiile de emitere"))
        self.assertTrue(heading.is_heading)
        self.assertEqual((heading.column, heading.colspan), (1, 5))
        self.assertFalse(any("Condițiile de emitere" in warning for warning in grid.warnings))
        self.assertEqual(len(document.tariffs.records), 164)


class TariffSubheadingTests(TestCase):
    def test_a12_propagates_condition_after_priced_row(self):
        files = sorted(DATA.glob("*categoria-salarial-pentru-bugetari*.pdf"))
        files += sorted(DATA.glob("*categoria-social-si-salarial*.pdf"))
        self.assertEqual(len(files), 2)
        for path in files:
            with self.subTest(source=path.name):
                doc = parse_source(path)
                records = [r for r in doc.tariffs.records if r.code == "A12"]
                self.assertEqual([r.value for r in records], ["Gratuit/15 EUR (2)", "Gratuit", "9 000 MDL", "Gratuit"])
                self.assertTrue(records[0].operation.startswith("Serviciul Airport Security Fast Track"))
                self.assertTrue(all(record.operation.startswith("Gratuit la achitarea bunurilor/serviciilor")
                                    for record in records[1:]))
                warning, = (warning for warning in doc.tariffs.warnings if "A12:" in warning)
                self.assertIn("предположительно служит заголовком", warning)
                chunks = [c for c in prepare_chunks(doc).chunks if c.metadata.get("code") == "A12"]
                self.assertTrue(all("Gratuit la achitarea bunurilor/serviciilor" in chunk.embedding_text
                                    for chunk in chunks[1:]))
