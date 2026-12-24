import re
import emoji
import contractions
import nltk
import spacy

from textblob import TextBlob
from langchain_community.document_loaders import TextLoader

from nltk import pos_tag
from nltk.corpus import wordnet
from nltk.stem import (
    WordNetLemmatizer,
    PorterStemmer,
    LancasterStemmer,
    SnowballStemmer
)
from nltk.tokenize import word_tokenize, TreebankWordDetokenizer


class TextCleaner:

    def __init__(self, text):
        self.text = text

    # 1. Convert text into lowercase
    def lower_case(self):
        print("\n--- 1. Lowercase Conversion ---")
        self.text = self.text.lower()
        print("Lowercase conversion completed.")

    # 2. Remove extra white spaces
    def remove_extra_spaces(self):
        print("\n--- 2. Removing Extra Spaces ---")
        self.text = re.sub(r"\s+", " ", self.text).strip()
        print("Extra spaces removed.")

    # 3. Remove special characters
    def remove_special_characters(self):
        print("\n--- 3. Removing Special Characters ---")
        self.text = re.sub(r"[^a-zA-Z0-9\s]", "", self.text)
        print("Special characters removed.")

    # 4. Remove URLs
    def remove_urls(self):
        print("\n--- 4. Removing URLs ---")
        self.text = re.sub(
            r"https?://\S+|www\.\S+",
            "",
            self.text,
            flags=re.IGNORECASE
        )
        print("URLs removed.")

    # 5. Remove HTML tags
    def remove_html_tags(self):
        print("\n--- 5. Removing HTML Tags ---")
        self.text = re.sub(r"<[^>]*>", "", self.text)
        print("HTML tags removed.")

    # 6. Remove duplicate sentences
    def remove_duplicate_sentences(self):
        print("\n--- 6. Removing Duplicate Sentences ---")

        sentences = re.split(
            r"(?<=[.!?])\s+|\r?\n+",
            self.text.strip()
        )

        unique_sentences = []
        seen = set()

        for sentence in sentences:
            sentence = sentence.strip()

            if not sentence:
                continue

            # Compare without case, repeated spaces or ending punctuation.
            normalized = re.sub(r"\s+", " ", sentence).casefold()
            normalized = re.sub(r"[.!?]+$", "", normalized).strip()

            if normalized not in seen:
                seen.add(normalized)
                unique_sentences.append(sentence)

        self.text = " ".join(unique_sentences)
        print("Duplicate sentences removed.")

    # 7. Remove emojis
    def remove_emojis(self):
        print("\n--- 7. Removing Emojis ---")
        self.text = emoji.replace_emoji(self.text, replace="")
        print("Emojis removed.")

    # 8. Expand contractions
    def expand_contractions(self):
        print("\n--- 8. Expanding Contractions ---")
        self.text = contractions.fix(self.text)
        print("Contractions expanded.")

    # 9. Correct spelling mistakes
    def correct_words(self):
        print("\n--- 9. Correcting Spelling Mistakes ---")
        self.text = str(TextBlob(self.text).correct())
        print("Spelling correction completed.")

    # Convert NLTK POS tags into WordNet POS tags.
    def get_wordnet_pos(self, tag):

        if tag.startswith("J"):
            return wordnet.ADJ
        elif tag.startswith("V"):
            return wordnet.VERB
        elif tag.startswith("N"):
            return wordnet.NOUN
        elif tag.startswith("R"):
            return wordnet.ADV

        # WordNet defaults to noun when no supported POS is supplied.
        return wordnet.NOUN

    # Download the NLTK data required by tokenization, POS tagging
    # and WordNet lemmatization.
    def download_nltk_resources(self):

        resources = [
            "punkt_tab",
            "averaged_perceptron_tagger_eng",
            "wordnet",
            "omw-1.4"
        ]

        for resource in resources:
            nltk.download(resource, quiet=True)

    # 10. Lemmatization: choose NLTK or spaCy
    def lemmatization(self):

        print("\n--- 10. Lemmatization ---")
        print("1. NLTK WordNet Lemmatizer")
        print("2. spaCy en_core_web_sm Lemmatizer")

        while True:
            choice = input(
                "Choose lemmatization method (1/2): "
            ).strip()

            if choice == "1":
                self.download_nltk_resources()

                lemmatizer = WordNetLemmatizer()

                # Tokenize the complete text.
                tokens = word_tokenize(self.text)

                # Find the part of speech of each token.
                tagged_words = pos_tag(tokens)

                lemmatized_words = []

                for word, tag in tagged_words:
                    wordnet_pos = self.get_wordnet_pos(tag)

                    lemma = lemmatizer.lemmatize(
                        word,
                        pos=wordnet_pos
                    )

                    lemmatized_words.append(lemma)

                # Reconstruct the text while preserving punctuation.
                detokenizer = TreebankWordDetokenizer()
                self.text = detokenizer.detokenize(lemmatized_words)

                print("NLTK WordNet Lemmatization completed.")
                return

            elif choice == "2":
                try:
                    nlp = spacy.load("en_core_web_sm")

                except OSError:
                    print("\nspaCy English model is not installed.")
                    print(
                        "Run this command in your terminal:\n"
                        "python -m spacy download en_core_web_sm"
                    )
                    return

                doc = nlp(self.text)

                # token.lemma_ gives the lemma of each spaCy token.
                # token.whitespace_ preserves the original spacing.
                self.text = "".join(
                    token.lemma_ + token.whitespace_
                    for token in doc
                )

                print("spaCy Lemmatization completed.")
                return

            else:
                print("Invalid choice! Enter 1 or 2.")

    # 11. Stemming: choose one of the three NLTK stemmers
    def stemming(self):

        print("\n--- 11. Stemming ---")
        print("1. Porter Stemmer")
        print("2. Lancaster Stemmer")
        print("3. Snowball Stemmer")

        while True:
            choice = input(
                "Choose stemming method (1/2/3): "
            ).strip()

            if choice == "1":
                stemmer = PorterStemmer()
                stemmer_name = "Porter Stemmer"
                break

            elif choice == "2":
                stemmer = LancasterStemmer()
                stemmer_name = "Lancaster Stemmer"
                break

            elif choice == "3":
                stemmer = SnowballStemmer("english")
                stemmer_name = "Snowball Stemmer"
                break

            else:
                print("Invalid choice! Enter 1, 2 or 3.")

        # Stem alphabetic words and leave other text unchanged.
        self.text = re.sub(
            r"[A-Za-z]+",
            lambda match: stemmer.stem(match.group()),
            self.text
        )

        print(f"{stemmer_name} completed.")

    # Display the current document text
    def display_text(self):

        print("\n========== CURRENT DOCUMENT TEXT ==========")
        print(self.text)
        print("===========================================")

    # Ask whether to perform an individual cleaning method
    def ask_user(self, heading, method):

        while True:
            choice = input(
                f"\nDo you want to perform '{heading}'? (yes/no): "
            ).strip().lower()

            if choice in ("yes", "y"):
                method()
                print("Status: Applied")
                self.display_text()
                return

            elif choice in ("no", "n"):
                print("Status: Skipped")
                return

            else:
                print("Invalid input! Please enter yes or no.")

    # Option 12: execute all 11 methods
    def perform_all_methods(self):

        # The order protects URLs and HTML before other text changes.
        # Spelling correction is done before lemmatization and stemming.
        all_steps = [
            ("Removing URLs", self.remove_urls),
            ("Removing HTML Tags", self.remove_html_tags),
            ("Removing Emojis", self.remove_emojis),
            ("Expanding Contractions", self.expand_contractions),
            ("Lowercase Conversion", self.lower_case),
            ("Removing Duplicate Sentences",
             self.remove_duplicate_sentences),
            ("Correcting Spelling Mistakes", self.correct_words),
            ("Lemmatization", self.lemmatization),
            ("Stemming", self.stemming),
            ("Removing Special Characters",
             self.remove_special_characters),
            ("Removing Extra Spaces", self.remove_extra_spaces)
        ]

        print("\n========== PERFORMING ALL 11 METHODS ==========")

        for heading, method in all_steps:
            print(f"\n>>> {heading}")
            method()

        print("\n========== ALL METHODS COMPLETED ==========")
        print("\nFINAL CLEANED TEXT:")
        self.display_text()

    # Display the menu and handle the user's selection
    def run(self):

        cleaning_steps = {
            1: ("Lowercase Conversion", self.lower_case),
            2: ("Removing Extra Spaces", self.remove_extra_spaces),
            3: ("Removing Special Characters",
                self.remove_special_characters),
            4: ("Removing URLs", self.remove_urls),
            5: ("Removing HTML Tags", self.remove_html_tags),
            6: ("Removing Duplicate Sentences",
                self.remove_duplicate_sentences),
            7: ("Removing Emojis", self.remove_emojis),
            8: ("Expanding Contractions", self.expand_contractions),
            9: ("Correcting Spelling Mistakes", self.correct_words),
            10: ("Lemmatization", self.lemmatization),
            11: ("Stemming", self.stemming)
        }

        while True:
            print("\n========== TEXT CLEANING APPLICATION ==========")
            print("1. Lowercase Conversion")
            print("2. Remove Extra Spaces")
            print("3. Remove Special Characters")
            print("4. Remove URLs")
            print("5. Remove HTML Tags")
            print("6. Remove Duplicate Sentences")
            print("7. Remove Emojis")
            print("8. Expand Contractions")
            print("9. Correct Spelling Mistakes")
            print("10. Lemmatization")
            print("11. Stemming")
            print("12. Perform All Cleaning Methods")
            print("13. Exit")
            print("================================================")

            choice = input("\nEnter your choice (1-13): ").strip()

            if not choice.isdigit():
                print("Invalid input! Enter a number from 1 to 13.")
                continue

            choice = int(choice)

            if choice in cleaning_steps:
                heading, method = cleaning_steps[choice]
                self.ask_user(heading, method)

            elif choice == 12:
                self.perform_all_methods()

            elif choice == 13:
                print("\nExiting Text Cleaning Application...")
                print("Final document text:")
                self.display_text()
                print("Thank you for using Text Cleaner!")
                break

            else:
                print("Invalid choice! Please select between 1 and 13.")


# Main program
if __name__ == "__main__":

    print("========== TEXT CLEANING APPLICATION ==========")

    try:
        # Load the text document using LangChain TextLoader.
        tloader = TextLoader("note.txt", encoding="utf-8")
        data = tloader.load()

        if not data:
            raise ValueError("The document contains no loaded content.")

        # Extract the document text.
        user_input = data[0].page_content

        print("\nDocument loaded successfully!")
        print(f"Source: {data[0].metadata.get('source', 'note.txt')}")

        # Create the TextCleaner object.
        cleaner = TextCleaner(user_input)

        # Start the menu-driven application.
        cleaner.run()

    except FileNotFoundError:
        print("\nError: note.txt was not found.")
        print("Place note.txt in the same folder as this Python file.")

    except UnicodeDecodeError:
        print("\nError: Could not read the document using UTF-8 encoding.")

    except Exception as error:
        print(f"\nAn unexpected error occurred: {error}")
