from transformers import pipeline

# Load the pre-trained question-answering model
qa_pipeline = pipeline("question-answering", model="distilbert-base-uncased-distilled-squad")

def ask_question(context, question):
    """
    Takes a context and a question, and uses the QA model to find the answer.
    """
    try:
        # Use the pipeline to predict the answer
        result = qa_pipeline(question=question, context=context)
        return result["answer"]
    except Exception as e:
        return f"An error occurred: {e}"

if __name__ == "__main__":
    print("Free Q&A Model using Hugging Face!")
    print("Please provide some context for the questions.")
    
    # Input context (text from which the model will extract answers)
    context = input("\nEnter the context (a paragraph or text):\n")
    
    while True:
        # Get the user's question
        question = input("\nEnter your question (or type 'exit' to quit): ")
        if question.lower() in ["exit", "quit"]:
            print("Goodbye!")
            break
        # Get the answer from the model
        answer = ask_question(context, question)
        print(f"\nAnswer: {answer}")
