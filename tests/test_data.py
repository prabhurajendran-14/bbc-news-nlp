from bbc_nlp.data import load_bbc


def test_load_from_zip_and_folder_agree(bbc_zip, tmp_path):
    from_zip = load_bbc(bbc_zip)
    assert len(from_zip) == 6
    assert list(from_zip["doc_id"]) == sorted(from_zip["doc_id"])
    assert from_zip.set_index("doc_id").at["sport/001.txt", "title"] == "Chelsea beat Arsenal"

    import zipfile

    zipfile.ZipFile(bbc_zip).extractall(tmp_path / "extracted")
    from_folder = load_bbc(tmp_path / "extracted")
    assert from_folder.equals(from_zip)
