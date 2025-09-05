class SmartPredictiveKeyboard:
    def __init__(self):
        self.bigram_model = defaultdict(list)
        self.trigram_model = defaultdict(list)
        self.word_frequencies = defaultdict(int)

    def train(self, text_data):
        """Train on user text data with more context"""
        sentences = text_data.lower().split('.')

        for sentence in sentences:
            words = ['<START>'] + sentence.strip().split() + ['<END>']

            # Build frequency dictionary
            for word in words:
                self.word_frequencies[word] += 1

            # Build bigram model
            for i in range(len(words) - 1):
                self.bigram_model[words[i]].append(words[i + 1])

            # Build trigram model
            for i in range(len(words) - 2):
                context = (words[i], words[i + 1])
                self.trigram_model[context].append(words[i + 2])

    def suggest_next_word(self, previous_words, num_suggestions=3):
        """Suggest next words based on previous words"""
        previous_words = [w.lower() for w in previous_words.split()]

        if len(previous_words) >= 2:
            # Use trigram if we have enough context
            context = tuple(previous_words[-2:])
            suggestions = self.trigram_model.get(context, [])
            if suggestions:
                return self._get_top_suggestions(suggestions, num_suggestions)

        # Fallback to bigram
        if previous_words:
            suggestions = self.bigram_model.get(previous_words[-1], [])
            if suggestions:
                return self._get_top_suggestions(suggestions, num_suggestions)

        # Fallback to most common words
        return self._get_most_common_words(num_suggestions)

    def _get_top_suggestions(self, suggestions, n):
        """Get top n suggestions based on frequency"""
        word_freq = defaultdict(int)
        for word in suggestions:
            word_freq[word] += 1

        return [word for word, _ in sorted(
            word_freq.items(),
            key=lambda x: x[1],
            reverse=True
        )[:n]]

    def _get_most_common_words(self, n):
        """Get most common words from training data"""
        return [word for word, _ in sorted(
            self.word_frequencies.items(),
            key=lambda x: x[1],
            reverse=True
        )[:n] if word not in ['<START>', '<END>']]

# Example usage with more realistic text
training_data = """
Hey, how are you doing today?
I'm doing pretty well, thanks for asking!
Would you like to grab lunch together?
Sure, what time works best for you?
How about meeting at noon?
That works perfectly for me.
Great, I'll see you at the usual place then.
Looking forward to catching up with you.
"""

# Create and train the smart keyboard
smart_keyboard = SmartPredictiveKeyboard()
smart_keyboard.train(training_data)

# Test with different contexts
test_phrases = [
    "how are",
    "would you",
    "see you",
    "looking forward",
    "works"
]

print("\nSmart Keyboard Suggestions:")
print("-" * 30)
for phrase in test_phrases:
    suggestions = smart_keyboard.suggest_next_word(phrase)
    print(f'Current phrase: "{phrase}"')
    print(f'Suggestions: {suggestions}\n')