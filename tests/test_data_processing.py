import unittest
from src.data.cleaning import clean_lyrics

class TestDataCleaning(unittest.TestCase):
    def test_clean_lyrics(self):
        input_text = "Hello\nWorld!@#"
        expected = "hello world"
        result = clean_lyrics(input_text)
        self.assertEqual(result, expected)

    def test_clean_lyrics_empty(self):
        result = clean_lyrics("")
        self.assertEqual(result, "")

    def test_clean_lyrics_non_string(self):
        result = clean_lyrics(123)
        self.assertEqual(result, "")

if __name__ == "__main__":
    unittest.main()