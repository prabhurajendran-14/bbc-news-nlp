import zipfile

import pytest

ARTICLES = {
    "sport/001.txt": "Chelsea beat Arsenal\n\nChelsea boss Jose Mourinho praised striker Didier Drogba after the league win.",
    "sport/002.txt": "Wales name squad\n\nWales coach Mike Ruddock named his Six Nations rugby squad.",
    "politics/001.txt": "Brown sets out plans\n\nChancellor Gordon Brown will set out the Budget on 16 March. Mr Brown said growth was strong.",
    "entertainment/001.txt": "Swank wins award\n\nHilary Swank, the Oscar-winning actress, will attend the premiere on 21 April.",
    "business/001.txt": "Yukos auction row\n\nThe Yukos auction took place in December.",
    "tech/001.txt": "Virus warning\n\nA new virus spreads by e-mail, security firms say.",
}


@pytest.fixture
def bbc_zip(tmp_path):
    path = tmp_path / "bbc-fulltext.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("bbc/README.TXT", "BBC dataset")
        for name, text in ARTICLES.items():
            archive.writestr(f"bbc/{name}", text)
    return path
