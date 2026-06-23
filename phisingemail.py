import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

def load_data():
    """Creates an expanded sample dataset containing phishing and safe emails."""
    emails = [
        # Phishing Emails (Label: 1)
        "URGENT: Your bank account is locked. Click here to verify identity: http://fake-bank-login.com",
        "Dear winner, you have won a $1,000,000 lottery! Click this link to claim cash immediately.",
        "Verify your Netflix password update right now or your subscription will be canceled.",
        "Suspicious login attempt detected. Reset your credentials at http://secure-update-login.net",
        "Free crypto giveaway! Deposit 0.1 BTC to double your wallet balance instantly.",
        
        # Safe Emails (Label: 0)
        "Hi John, are we still meeting today at 3 PM for the project discussion? Let me know.",
        "Your monthly credit card statement for June 2026 is now available online. Thank you.",
        "Dear student, please find attached the weekly schedule and reading materials.",
        "Thanks for subscribing to our weekly technology newsletter. Your first edition is inside.",
        "Hey, mom wants to know if you are coming over for dinner this Sunday. Text me back."
    ]
    
    # 1 = Phishing, 0 = Safe
    labels = [1, 1, 1, 1, 1, 0, 0, 0, 0, 0]
    return emails, labels

def main():
    print("=============================================")
    print("    🎣 PHISHING EMAIL DETECTION MODEL 🎣    ")
    print("=============================================")
    
    # 1. Load Dataset
    print("[+] Loading email dataset...")
    emails, labels = load_data()
    
    # 2. Split into Training and Testing Sets (Fixed parameter here)
    X_train, X_test, y_train, y_test = train_test_split(emails, labels, test_size=0.3, random_state=42)
    
    # 3. Feature Extraction
    print("[+] Extracting text features using CountVectorizer...")
    vectorizer = CountVectorizer(stop_words='english')
    X_train_vectorized = vectorizer.fit_transform(X_train)
    X_test_vectorized = vectorizer.transform(X_test)
    
    # 4. Train the Model
    print("[+] Training Multinomial Naive Bayes model...")
    model = MultinomialNB()
    model.fit(X_train_vectorized, y_train)
    
    # 5. Model Evaluation
    print("[+] Evaluating performance...")
    predictions = model.predict(X_test_vectorized)
    
    accuracy = accuracy_score(y_test, predictions)
    matrix = confusion_matrix(y_test, predictions)
    
    # Display performance metrics
    print("\n" + "="*45)
    print("             📊 MODEL METRICS 📊            ")
    print("="*45)
    print(f"Model Accuracy: {accuracy * 100:.2f}%\n")
    
    print("Confusion Matrix:")
    print(matrix)
    print("\nDetailed Classification Report:")
    print(classification_report(y_test, predictions, target_names=["Safe", "Phishing"], zero_division=0))
    print("="*45)

    # 6. Live Test Sample Interactivity
    print("\n💡 Test a custom email simulation:")
    test_email = input("Enter an email body to analyze: ").strip()
    
    if test_email:
        test_vector = vectorizer.transform([test_email])
        prediction = model.predict(test_vector)[0]
        result_label = "🚨 PHISHING ALERT" if prediction == 1 else "✅ SAFE EMAIL"
        print(f"Prediction Result: {result_label}")
    print("="*45)

if __name__ == "__main__":
    main()