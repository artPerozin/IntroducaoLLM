from transformers import pipeline
from sentence_transformers import SentenceTransformer, util
import random

class AdvancedNLPChatbot:
    def __init__(self):
        self.sentiment_analyzer = pipeline("sentiment-analysis")
        self.qa_pipeline = pipeline("question-answering")
        self.sentence_model = SentenceTransformer('all-MiniLM-L6-v2')

        # Knowledge base for question answering
        self.knowledge_base = """
        Natural Language Processing (NLP) is a branch of artificial intelligence that helps
        computers understand, interpret, and manipulate human language. NLP combines
        computational linguistics, machine learning, and deep learning models.

        Some key applications of NLP include:
        1. Sentiment Analysis: Determining the emotional tone of text
        2. Machine Translation: Converting text from one language to another
        3. Text Classification: Categorizing text into predefined categories
        4. Named Entity Recognition: Identifying entities like names, locations in text
        5. Question Answering: Automatically answering questions based on given context
        """

        # Encode knowledge base for semantic search
        self.knowledge_embeddings = self.sentence_model.encode(
            [sent for sent in self.knowledge_base.split('\n') if sent.strip()]
        )

        # Response templates
        self.responses = {
            'POSITIVE': [
                "That's great to hear! 😊",
                "Wonderful! Tell me more!",
                "I'm glad you're feeling positive!",
                "That's the spirit! 🌟"
            ],
            'NEGATIVE': [
                "I'm sorry you're feeling this way. Would you like to talk about it?",
                "That sounds challenging. How can I help?",
                "I understand this is difficult. Let's talk it through.",
                "I'm here to listen and help if I can. 🤗"
            ],
            'NEUTRAL': [
                "I see. Tell me more about that.",
                "Interesting perspective. Would you like to elaborate?",
                "I understand. What are your thoughts on this?",
                "Let's explore that further."
            ],
            'DEFAULT': [
                "I'm not sure I fully understand. Could you rephrase that?",
                "That's interesting! Tell me more.",
                "I'm learning new things from our conversation.",
                "Let's explore this topic further."
            ]
        }

    def find_relevant_context(self, query):
        """Find relevant context from knowledge base using semantic search"""
        query_embedding = self.sentence_model.encode(query)
        similarities = util.cos_sim(query_embedding, self.knowledge_embeddings)[0]
        best_match_idx = similarities.argmax()
        return self.knowledge_base.split('\n')[best_match_idx].strip()

    def answer_question(self, question):
        """Answer questions using the QA pipeline"""
        context = self.find_relevant_context(question)
        if not context:
            return random.choice(self.responses['DEFAULT'])

        result = self.qa_pipeline(question=question, context=context)
        return result['answer']

    def analyze_sentiment(self, text):
        """Analyze the sentiment of input text"""
        result = self.sentiment_analyzer(text)
        return result[0]['label'], result[0]['score']

    def get_response(self, text):
        """Generate appropriate response based on input"""
        # Check if input is a question
        if '?' in text:
            return self.answer_question(text)

        # Analyze sentiment and respond accordingly
        sentiment, confidence = self.analyze_sentiment(text)

        if confidence < 0.7:
            sentiment = 'NEUTRAL'

        return random.choice(self.responses[sentiment])

    def chat(self):
        """Main chat loop"""
        print("AI: Hello! I'm an NLP-powered chatbot. I can:")
        print("    - Answer questions about NLP")
        print("    - Analyze sentiments")
        print("    - Have a general conversation")
        print("Type 'exit' to end our conversation.")

        while True:
            user_input = input("\nYou: ").strip()

            if user_input.lower() == 'exit':
                print("AI: Goodbye! It was nice chatting with you!")
                break

            response = self.get_response(user_input)

            # For demonstration, show sentiment analysis results
            sentiment, confidence = self.analyze_sentiment(user_input)

            print(f"\nAI: {response}")
            print(f"[Debug - Sentiment: {sentiment}, Confidence: {confidence:.2f}]")

# Create and run the chatbot
chatbot = AdvancedNLPChatbot()
chatbot.chat()