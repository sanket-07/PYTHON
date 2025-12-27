import streamlit as st 
import pickle 
import string 
import nltk 
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

nltk.download('punkt')
nltk.download('stopwords')
ps = PorterStemmer()

def transform_text(text):
    text = text.lower()
    tokens = nltk.word_tokenize(text)
    tokens = [t for t in tokens if t.isalnum()]
    tokens = [t for t in tokens if t not in stopwords.words('english')]
    tokens = [ps.stem(t) for t in tokens]
    return " ".join(tokens)

try :
    tfdif = pickle.load(open('models/vectorizer.pkl','rb'))
    model = pickle.load(open('models/model.pkl','rb'))
    
except :
    st.error(
        "Model Fileds not Found . Please Check Directory"
    )
    


st.set_page_config(page_title="Spam Classifier",layout="centered")    
st.title("Email/SMS Spam Classifier")

input_sms = st.text_area("Enter the message")

spam_word = ['free', 'win', 'winner', 'cash', 'prize', 'urgent', 'claim', 'congratulations', 'offer', 'click', 'buy', 'purchase', 'subscribe', 'limited', 'now', 'call', 'text', 'reply', 'selected']
if st.button("Predict"):
    
    if not input_sms.strip():
        st.warning("Please enter a message")
        st.stop()
    transfrom_sms = transform_text(input_sms)
    vector_input = tfdif.transform([transfrom_sms])
    model_prediction = model.predict(vector_input)[0]
    spam_count = sum(word in input_sms.lower() for word in spam_word)
    force_spam = spam_count >= 2
    final_prediction = 1 if force_spam else model_prediction
        
        
    st.subheader('Prediction Result')
        
    if final_prediction == 1:
        st.error("Spam Message result")
    else:
        st.success("Not Spam (Not Message)")
        