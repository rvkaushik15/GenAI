"""
Reusable permission-based text cleaning module.
Input text is passed directly to TextCleaner.
"""

import re
import emoji
import contractions
import nltk
import spacy

from textblob import TextBlob
from nltk import pos_tag
from nltk.corpus import wordnet
from nltk.stem import WordNetLemmatizer, PorterStemmer, LancasterStemmer, SnowballStemmer
from nltk.tokenize import word_tokenize


class TextCleaner:
    def __init__(self, text):
        if not isinstance(text, str):
            raise TypeError("Input data must be a string.")
        self.original_text = text
        self.text = text
        self.tokens = []

    # 1. Text extraction: input is supplied through the constructor.
    def text_extraction(self):
        print("\n--- 1. Text Extraction ---")
        print("Input text received successfully.")
        return self.text

    # 2. Remove HTML tags
    def remove_html_tags(self):
        self.text = re.sub(r"<[^>]*>", "", self.text)

    # 3. Remove URLs
    def remove_urls(self):
        self.text = re.sub(r"https?://\S+|www\.\S+", "", self.text, flags=re.IGNORECASE)

    # 4. Lowercase
    def lower_case(self):
        self.text = self.text.lower()

    # 5. Expand contractions
    def expand_contractions(self):
        self.text = contractions.fix(self.text)

    # 6. Remove emojis
    def remove_emojis(self):
        self.text = emoji.replace_emoji(self.text, replace="")

    # 7. Correct spellings
    def correct_spellings(self):
        self.text = str(TextBlob(self.text).correct())

    # 8. Remove punctuation, preserving sentence boundaries as newlines (TextBlob)
    def remove_punctuation(self):
        self.text = re.sub(r"[.!?]+", "\n", self.text)
        self.text = re.sub(r"[^\w\s]|_", "", self.text)

    # 9. Remove extra whitespaces, retaining line breaks between sentences
    def remove_extra_whitespaces(self):
        lines = [re.sub(r"[ \t]+", " ", line).strip() for line in self.text.splitlines()]
        self.text = "\n".join(line for line in lines if line)

    # 10. Remove duplicate sentences
    def remove_duplicate_sentences(self):
        sentences = re.split(r"\r?\n+", self.text.strip())
        unique_sentences = []
        seen = set()
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            normalized = re.sub(r"\s+", " ", sentence).casefold()
            if normalized not in seen:
                seen.add(normalized)
                unique_sentences.append(sentence)
        self.text = " ".join(unique_sentences)

    @staticmethod
    def _download_nltk_resources(resources):
        for resource in resources:
            nltk.download(resource, quiet=True)

    # 11. Tokenization
    def tokenization(self):
        self._download_nltk_resources(["punkt_tab"])
        self.tokens = word_tokenize(self.text)
        print("Tokens:", self.tokens)
        return self.tokens

    @staticmethod
    def _get_wordnet_pos(tag):
        if tag.startswith("J"):
            return wordnet.ADJ
        if tag.startswith("V"):
            return wordnet.VERB
        if tag.startswith("N"):
            return wordnet.NOUN
        if tag.startswith("R"):
            return wordnet.ADV
        return wordnet.NOUN

    # 12A. Lemmatization
    def lemmatization(self):
        print("\nSelect lemmatizer:")
        print("1. NLTK WordNet Lemmatizer")
        print("2. spaCy Lemmatizer")
        while True:
            choice = input("Choose (1/2): ").strip()
            if choice == "1":
                self._download_nltk_resources([
                    "averaged_perceptron_tagger_eng", "wordnet", "omw-1.4"
                ])
                if not self.tokens:
                    self.tokenization()
                positions = [i for i, token in enumerate(self.tokens) if token.isalpha()]
                words = [self.tokens[i] for i in positions]
                tagged = pos_tag(words)
                lemmatizer = WordNetLemmatizer()
                for index, (word, tag) in zip(positions, tagged):
                    self.tokens[index] = lemmatizer.lemmatize(
                        word, pos=self._get_wordnet_pos(tag)
                    )
                self._update_text_from_tokens()
                print("NLTK lemmatization completed.")
                return
            if choice == "2":
                try:
                    nlp = spacy.load("en_core_web_sm")
                except OSError as error:
                    raise OSError(
                        "Install the spaCy model with: "
                        "python -m spacy download en_core_web_sm"
                    ) from error
                if not self.tokens:
                    self.tokenization()
                positions = [i for i, token in enumerate(self.tokens) if token.isalpha()]
                words = [self.tokens[i] for i in positions]
                doc = nlp(" ".join(words))
                for index, token in zip(positions, doc):
                    self.tokens[index] = token.lemma_
                self._update_text_from_tokens()
                print("spaCy lemmatization completed.")
                return
            print("Invalid choice. Enter 1 or 2.")

    # 12B. Stemming
    def stemming(self):
        print("\nSelect stemmer:")
        print("1. Porter Stemmer")
        print("2. Lancaster Stemmer")
        print("3. Snowball Stemmer")
        stemmers = {
            "1": (PorterStemmer(), "Porter"),
            "2": (LancasterStemmer(), "Lancaster"),
            "3": (SnowballStemmer("english"), "Snowball")
        }
        while True:
            choice = input("Choose (1/2/3): ").strip()
            if choice in stemmers:
                stemmer, name = stemmers[choice]
                break
            print("Invalid choice. Enter 1, 2 or 3.")
        if not self.tokens:
            self.tokenization()
        self.tokens = [
            stemmer.stem(token) if token.isalpha() else token
            for token in self.tokens
        ]
        self._update_text_from_tokens()
        print(f"{name} stemming completed.")

    def _update_text_from_tokens(self):
        self.text = " ".join(self.tokens)

    @staticmethod
    def _ask_permission(operation):
        while True:
            answer = input(f"\nDo you want to perform {operation}? (yes/no): ").strip().lower()
            if answer in ("yes", "y"):
                return True
            if answer in ("no", "n"):
                return False
            print("Please enter yes or no.")

    def _show_text(self):
        print("\nCurrent text:")
        print(self.text)

    # Run every operation in order, asking permission for each one.
    def perform_all_methods(self):
        steps = [
            ("1. Text Extraction", self.text_extraction),
            ("2. Remove HTML Tags", self.remove_html_tags),
            ("3. Remove URLs", self.remove_urls),
            ("4. Lowercase", self.lower_case),
            ("5. Expand Contractions", self.expand_contractions),
            ("6. Remove Emojis", self.remove_emojis),
            ("7. Correct Spellings", self.correct_spellings),
            ("8. Remove Punctuation", self.remove_punctuation),
            ("9. Remove Extra Whitespaces", self.remove_extra_whitespaces),
            ("10. Remove Duplicate Sentences", self.remove_duplicate_sentences),
            ("11. Tokenization", self.tokenization)
        ]

        print("\n========== TEXT CLEANING PROCESS ==========")
        for name, method in steps:
            if self._ask_permission(name):
                method()
                self._show_text()
            else:
                print(f"{name} skipped.")

        if self._ask_permission("12A. Lemmatization"):
            self.lemmatization()
            self._show_text()
        else:
            print("Lemmatization skipped.")

        if self._ask_permission("12B. Stemming"):
            self.stemming()
            self._show_text()
        else:
            print("Stemming skipped.")

        print("\n========== CLEANING COMPLETED ==========")
        return self.text

    def get_cleaned_data(self):
        return self.text

    def get_tokens(self):
        return self.tokens.copy()


# Also allow the lowercase class name requested.
text_cleaner = TextCleaner
