import csv
from pathlib import Path


ROOT = Path(__file__).parents[1]


def test_base_languages_use_available_dialect_coordinate_evidence():
    with (ROOT / "cldf/languages.csv").open(encoding="utf-8", newline="") as stream:
        languages = {row["ID"]: row for row in csv.DictReader(stream)}
    with (ROOT / "cldf/dialects.csv").open(encoding="utf-8", newline="") as stream:
        dialects = list(csv.DictReader(stream))

    parents_with_points = {
        row["Language_ID"]
        for row in dialects
        if row["Latitude"] and row["Longitude"]
    }
    assert all(
        languages[parent]["Latitude"] and languages[parent]["Longitude"]
        for parent in parents_with_points
    )


def test_only_geographically_undefined_languages_lack_coordinates():
    with (ROOT / "cldf/languages.csv").open(encoding="utf-8", newline="") as stream:
        missing = {
            row["ID"] for row in csv.DictReader(stream)
            if not row["Latitude"] or not row["Longitude"]
        }
    # Reconstructed nodes represent language stages or subgroup ancestors rather
    # than point locations, so they deliberately have no map coordinates.
    # Vedda's historical source localities have not yet been georeferenced;
    # the ingestion checklist permits unknown coordinates rather than invented points.
    assert missing == {
        "Kassite",  # Zoller comparison; no defensible point in the pinned registry.
        "PBr", "PHN", "TurkicUnspec", "PSTDr", "PSD1", "PSD2", "PCDr", "PKMDr", "PNDr",
        "PKher", "PreMu", "PSG", "PGR", "PKJ",  # reconstructed Munda stages.
        "PBG",  # Proto-Bodo-Garo.
        "PKC", "PCC", "PNC", "PPC", "PSPC",  # Proto-Kuki-Chin and its branches.
        "PKus",  # Aaley and Bodt's ground forms of Kusunda.
        "Paniya", "Saurashtra", "Kurmali",  # Census source lacks precise site coordinates.
        "MalPaharia", "Sanori", "Bilaspuri", "Wagdi",  # Survey localities recorded; exact coordinates not asserted.
        "Pattapu",  # Lindgren supplies no defensible Pattapu locality point.
        # Historical specimens name administrative areas, not elicitation points.
        "Kaikadi", "Yerukula", "Holiya", "Northern Hindko", "Hinduri",
        "Sik",  # Sikalgari: LSI xi specimen from Sampgaon taluka; formerly Gujarati's point.
        # Archived numeral sources give language distributions only. Their source
        # READMEs explicitly retain blank coordinates instead of guessed points.
        "Aranadan", "Mullu Kurumba", "Kumarbhag Paharia", "Kakkala", "Khirwar",
        "Korra Koraga", "Aheri Gondi", "Adilabad Gondi", "Jennu Kurumba",
        "Eastern Muria", "Dandami Maria", "Maria (India)",
        # Nair 2013 and Behera 2022 name community areas; the registry's Location says so.
        "Cholanaickan", "Kanikkaran", "Malamuthan", "Malaveda", "Birjia",
        "Tanchangya", "Chenchu", "Kurichiya",  # No locality recorded yet.
    }
