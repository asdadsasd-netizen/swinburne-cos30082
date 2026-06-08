# Import necessary libraries
import os
from transformers import BertTokenizer, BertForQuestionAnswering
import torch


os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"
# Function to load the model and tokenizer
def load_model():
    print("Loading the BERT model and tokenizer...")
    tokenizer = BertTokenizer.from_pretrained("bert-large-uncased-whole-word-masking-finetuned-squad")
    model = BertForQuestionAnswering.from_pretrained("bert-large-uncased-whole-word-masking-finetuned-squad")
    return tokenizer, model

# Function to perform question answering
def answer_question(question, context, tokenizer, model):
    # Tokenize the input
    inputs = tokenizer.encode_plus(question, context, add_special_tokens=True, return_tensors="pt")
    input_ids = inputs["input_ids"].tolist()[0]

    # Get model outputs
    outputs = model(**inputs)
    answer_start_scores = outputs.start_logits
    answer_end_scores = outputs.end_logits

    # Get the most probable start and end token positions
    answer_start = torch.argmax(answer_start_scores)
    answer_end = torch.argmax(answer_end_scores) + 1

    # Decode the answer tokens
    answer = tokenizer.convert_tokens_to_string(tokenizer.convert_ids_to_tokens(input_ids[answer_start:answer_end]))
    return answer

def main():
    # Load model and tokenizer
    tokenizer, model = load_model()

    # Loop to allow multiple inputs
    while True:
        # Define context and get user question
        context = (
            "The Great Wall of China is a historical fortification located in northern China. "
            "It was built to protect against invasions and raids from nomadic groups. "
            "The wall stretches over 13,000 miles and is one of the most iconic landmarks in the world."
        )
        question = input("\nEnter your question (or type 'exit' to quit): ")

        if question.lower() == "exit":
            print("Exiting the program. Goodbye!")
            break

        # Get the answer
        print("Processing...")
        answer = answer_question(question, context, tokenizer, model)

        # Print the result
        print(f"Question: {question}")
        print(f"Answer: {answer}")


