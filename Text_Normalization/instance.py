import re
import string
import emoji
import contractions
from pathlib import Path
from textblob import TextBlob
from langchain_community.document_loaders import TextLoader


class TextCleaning:

    def __init__(self, data):
        self.data = data

    # 1. Lowercase
    def lowercase(self):
        self.data = self.data.lower().strip()

    # 2. Remove extra spaces
    def remove_extra_spaces(self):
        self.data = re.sub(r'\s+', ' ', self.data).strip()

    # 3. Remove special characters except full stops
    def remove_special_characters(self):
        self.data = re.sub(
            r'[^a-zA-Z0-9\s.]', '', self.data
        ).strip()

    # 4. Remove URLs
    def remove_urls(self):
        pattern = (r'https?://[^\s<>]+|www\.[^\s<>]+|'
                   r'\b(?:[\w-]+\.)+(?:com|net|org|in|edu|gov|io|co)\b'
                   r'(?:/[^\s<>]*)?')

        self.data = re.sub(
            pattern, '', self.data, flags=re.IGNORECASE
        ).strip()

    # 5. Remove HTML tags
    def remove_html_tags(self):
        self.data = re.sub(r'<[^>]+>', ' ', self.data).strip()

    # 6. Remove duplicate sentences
    def remove_duplicate_sentences(self):
        data_list = re.split(r'(?<=[.!?])\s+', self.data)

        updated_list = []

        for sentence in data_list:
            sentence = sentence.strip()

            if sentence and sentence not in updated_list:
                updated_list.append(sentence)

        self.data = ' '.join(updated_list)

    # 7. Convert emojis into words
    def convert_emojis(self):
        self.data = emoji.demojize(self.data)

    # 8. Expand contractions
    def expand_contractions(self):
        self.data = contractions.fix(self.data)

    # 9. Correct spelling
    def correct_spelling(self):
        self.data = str(TextBlob(self.data).correct())

    # 10. Remove punctuation
    def remove_punctuation(self):
        self.data = self.data.translate(
            str.maketrans('', '', string.punctuation)
        )

    # 11. Return final cleaned text
    def clean_text(self):
        return self.data


if __name__ == '__main__':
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