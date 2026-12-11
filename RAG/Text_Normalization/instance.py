"""Small, optional text-cleaning operations used by the learning notebooks."""

from __future__ import annotations

from pathlib import Path
import re
import string


class TextCleaning:

    def __init__(self, data):
        if not isinstance(data, str):
            raise TypeError("TextCleaning expects text as a string.")
        self.data = data

    def lowercase(self):
        self.data = self.data.lower().strip()
        return self.data

    def remove_extra_spaces(self):
        """Normalize horizontal whitespace without collapsing paragraphs."""
        lines = [re.sub(r"[ \t\f\v]+", " ", line).strip() for line in self.data.splitlines()]
        self.data = "\n".join(lines)
        self.data = re.sub(r"\n[ \t]*\n(?:[ \t]*\n)+", "\n\n", self.data).strip()
        return self.data

    def remove_special_characters(self):
        self.data = re.sub(
            r'[^\w\s.]', '', self.data, flags=re.UNICODE
        ).strip()
        return self.data

    def remove_urls(self):
        pattern = r"https?://[^\s<>]+|www\.[^\s<>]+"

        self.data = re.sub(
            pattern, '', self.data, flags=re.IGNORECASE
        ).strip()
        return self.data

    def remove_html_tags(self):
        self.data = re.sub(r'<[^>]+>', ' ', self.data).strip()
        return self.data

    def remove_duplicate_sentences(self):
        """Remove exact repeated sentences while keeping their first occurrence.

        Commas are deliberately not sentence boundaries. Paragraph boundaries
        remain present after the operation.
        """
        seen = set()
        paragraphs = re.split(r"\n\s*\n", self.data)
        cleaned_paragraphs = []
        for paragraph in paragraphs:
            sentences = re.split(r"(?<=[.!?])(?=\s|$)", paragraph)
            unique_sentences = []
            for sentence in sentences:
                sentence = sentence.strip()
                key = re.sub(r"\s+", " ", sentence).casefold()
                if sentence and key not in seen:
                    seen.add(key)
                    unique_sentences.append(sentence)
            if unique_sentences:
                cleaned_paragraphs.append(" ".join(unique_sentences))
        self.data = "\n\n".join(cleaned_paragraphs)
        return self.data

    def convert_emojis(self):
        import emoji

        self.data = emoji.demojize(self.data)
        return self.data

    def expand_contractions(self):
        import contractions

        self.data = contractions.fix(self.data)
        return self.data

    def correct_spelling(self):
        from textblob import TextBlob

        self.data = str(TextBlob(self.data).correct())
        return self.data

    def remove_punctuation(self):
        self.data = self.data.translate(
            str.maketrans('', '', string.punctuation)
        )
        return self.data

    def normalize_for_retrieval(self):
        """Apply the intentionally minimal, information-preserving RAG cleanup.

        Semantic search benefits from retaining case-sensitive technical terms,
        URLs, punctuation, Unicode, mathematical notation, and file paths.
        Only unnecessary horizontal whitespace is normalized here.
        """
        return self.remove_extra_spaces()

    def clean_text(self):
        return self.data


if __name__ == '__main__':
    from langchain_community.document_loaders import TextLoader

    note_path = Path(__file__).resolve().parent / 'note.txt'
    if not note_path.is_file():
        raise SystemExit(f'File not found: {note_path}')
    documents = TextLoader(
        str(note_path), encoding='utf-8'
    ).load()
    data = documents[0].page_content if documents else ''
    # Create object
    cleaner = TextCleaning(data)

    while True:

        print('\n========== TEXT CLEANING OPTIONS ==========')

        print('1. Lowercase')
        print('2. Remove extra spaces')
        print('3. Remove special characters')
        print('4. Remove URLs')
        print('5. Remove HTML tags')
        print('6. Remove duplicate sentences')
        print('7. Convert emojis into words')
        print('8. Expand contractions')
        print('9. Correct spelling')
        print('10. Remove punctuation')
        print('11. Display final cleaned text and exit')

        print('===========================================')

        choice = input('Enter your choice: ').strip()

        if choice == '1':
            cleaner.lowercase()
            print('Lowercase operation completed.')

        elif choice == '2':
            cleaner.remove_extra_spaces()
            print('Extra spaces removed.')

        elif choice == '3':
            cleaner.remove_special_characters()
            print('Special characters removed.')

        elif choice == '4':
            cleaner.remove_urls()
            print('URLs removed.')

        elif choice == '5':
            cleaner.remove_html_tags()
            print('HTML tags removed.')

        elif choice == '6':
            cleaner.remove_duplicate_sentences()
            print('Duplicate sentences removed.')

        elif choice == '7':
            cleaner.convert_emojis()
            print('Emojis converted into words.')

        elif choice == '8':
            cleaner.expand_contractions()
            print('Contractions expanded.')

        elif choice == '9':
            cleaner.correct_spelling()
            print('Spelling correction completed.')

        elif choice == '10':
            cleaner.remove_punctuation()
            print('Punctuation removed.')

        elif choice == '11':
            final_text = cleaner.clean_text()

            print('\n========== FINAL CLEANED TEXT ==========\n')
            print(final_text)

            break

        else:
            print('Invalid choice. Please enter a number from 1 to 11.')
