from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import logging
import os
import requests
import json
import numpy as np
import tensorflow as tf
from tensorflow import keras

# Configure logging
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ----------------- Model Download Function -----------------
def download_model_from_dropbox(url, destination):
    """Download model file from Dropbox if it doesn't exist"""
    if os.path.exists(destination):
        print(f"📦 Model file already exists at {destination}")
        return True
    
    print(f"📥 Downloading model from Dropbox...")
    try:
        # Convert Dropbox share link to direct download link
        download_url = url.replace('dl=0', 'dl=1')
        
        # Create models directory if it doesn't exist
        os.makedirs(os.path.dirname(destination), exist_ok=True)
        
        # Download the file
        response = requests.get(download_url, stream=True)
        response.raise_for_status()
        
        total_size = int(response.headers.get('content-length', 0))
        block_size = 8192
        downloaded = 0
        
        with open(destination, 'wb') as f:
            for chunk in response.iter_content(chunk_size=block_size):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total_size > 0:
                        progress = (downloaded / total_size) * 100
                        print(f"⏳ Download progress: {progress:.1f}%", end='\r')
        
        print(f"\n✅ Model downloaded successfully to {destination}")
        return True
    except Exception as e:
        print(f"❌ Error downloading model: {e}")
        logger.error(f"Error downloading model: {e}")
        return False

# ----------------- Startup: load model and NLP resources -----------------
MODEL_URL_LR = "https://www.dropbox.com/scl/fi/1n8ploaxkfzaxcm73w032/Logistic_Reg.joblib?rlkey=5gmmhrxyasdq45y6ag0jmss41&st=dqr25cj3&dl=0"
MODEL_URL_MNB = "https://www.dropbox.com/scl/fi/05w6ceyclq36rad5389fx/MNB.joblib?rlkey=h17ahoimy80d159numhqrytzv&st=bkagljmc&dl=0"
MODEL_URL_SGD = "https://www.dropbox.com/scl/fi/exh5rtahplna9nc6o1t7n/SGD.joblib?rlkey=7zxrntbksump23xsz2mj3xyrk&st=f5frsh5j&dl=0"
MODEL_URL_CNB = "https://www.dropbox.com/scl/fi/ien488hvb8z4bfre4h72b/CNB.joblib?rlkey=s0yxtl55jap2w5mhw5izizma5&st=hy5vb5co&dl=0"
MODEL_URL_BNB = "https://www.dropbox.com/scl/fi/2tdfx3upxnzgy8aejlp68/BNB.joblib?rlkey=fbelp9780rrnmdmc77emrry9q&st=mh0876hc&dl=0"
MODEL_URL_NEURAL = "https://www.dropbox.com/scl/fi/mutw093igsk82qxtdkthd/Neural.keras?rlkey=4o26e91yybhbzka5pcalfjids&st=9z34k5vj&dl=0"

MODEL_PATH_LR = "models/Logistic_Reg.joblib"
MODEL_PATH_MNB = "models/MNB.joblib"
MODEL_PATH_SGD = "models/SGD.joblib"
MODEL_PATH_CNB = "models/CNB.joblib"
MODEL_PATH_BNB = "models/BNB.joblib"
MODEL_PATH_NEURAL = "models/Neural.keras"

# Download models if needed
download_model_from_dropbox(MODEL_URL_LR, MODEL_PATH_LR)
download_model_from_dropbox(MODEL_URL_MNB, MODEL_PATH_MNB)
download_model_from_dropbox(MODEL_URL_SGD, MODEL_PATH_SGD)
download_model_from_dropbox(MODEL_URL_CNB, MODEL_PATH_CNB)
download_model_from_dropbox(MODEL_URL_BNB, MODEL_PATH_BNB)
download_model_from_dropbox(MODEL_URL_NEURAL, MODEL_PATH_NEURAL)

try:
    pipe_lr = joblib.load(MODEL_PATH_LR)       # load Logistic Regression model
    logger.info(f"Logistic Regression model loaded successfully from {MODEL_PATH_LR}")
    print(f"✅ Logistic Regression model loaded successfully from {MODEL_PATH_LR}")
except Exception as e:
    logger.error(f"Error loading Logistic Regression model: {e}")
    print(f"❌ Error loading Logistic Regression model: {e}")
    pipe_lr = None

try:
    pipe_mnb = joblib.load(MODEL_PATH_MNB)     # load Multinomial Naive Bayes model
    logger.info(f"MNB model loaded successfully from {MODEL_PATH_MNB}")
    print(f"✅ MNB model loaded successfully from {MODEL_PATH_MNB}")
except Exception as e:
    logger.error(f"Error loading MNB model: {e}")
    print(f"❌ Error loading MNB model: {e}")
    pipe_mnb = None

try:
    pipe_sgd = joblib.load(MODEL_PATH_SGD)     # load SGD Classifier model
    logger.info(f"SGD model loaded successfully from {MODEL_PATH_SGD}")
    print(f"✅ SGD model loaded successfully from {MODEL_PATH_SGD}")
except Exception as e:
    logger.error(f"Error loading SGD model: {e}")
    print(f"❌ Error loading SGD model: {e}")
    pipe_sgd = None

try:
    pipe_cnb = joblib.load(MODEL_PATH_CNB)     # load Complement Naive Bayes model
    logger.info(f"CNB model loaded successfully from {MODEL_PATH_CNB}")
    print(f"✅ CNB model loaded successfully from {MODEL_PATH_CNB}")
except Exception as e:
    logger.error(f"Error loading CNB model: {e}")
    print(f"❌ Error loading CNB model: {e}")
    pipe_cnb = None

try:
    pipe_bnb = joblib.load(MODEL_PATH_BNB)     # load Bernoulli Naive Bayes model
    logger.info(f"BNB model loaded successfully from {MODEL_PATH_BNB}")
    print(f"✅ BNB model loaded successfully from {MODEL_PATH_BNB}")
except Exception as e:
    logger.error(f"Error loading BNB model: {e}")
    print(f"❌ Error loading BNB model: {e}")
    pipe_bnb = None

# Load Neural Network model and related files
try:
    model_neural = keras.models.load_model(MODEL_PATH_NEURAL)
    logger.info(f"Neural Network model loaded successfully from {MODEL_PATH_NEURAL}")
    print(f"✅ Neural Network model loaded successfully from {MODEL_PATH_NEURAL}")
    
    # Load vocabulary and stopwords for neural model
    with open("tv_vocab.json", "r", encoding="utf-8") as f:
        vocab = json.load(f)
    
    with open("stopwords.json", "r", encoding="utf-8") as f:
        stop_words_neural = set(json.load(f))
    
    # Setup text vectorizer
    vectorizer = tf.keras.layers.TextVectorization(
        ragged=True,
        max_tokens=20000,
        output_mode='int',
        output_sequence_length=50
    )
    vectorizer.set_vocabulary(vocab)
    
    print(f"✅ Neural model vectorizer configured")
    
except Exception as e:
    logger.error(f"Error loading Neural Network model: {e}")
    print(f"❌ Error loading Neural Network model: {e}")
    model_neural = None
    vectorizer = None
    stop_words_neural = None

# Ensure NLTK data is available. In production you should pre-download and package these.
print("📚 Downloading NLTK data...")
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)
STOP_WORDS = set(stopwords.words('english'))
print("✅ NLTK data ready")

# ----------------- Preprocessing (must match training preprocessing) ----------
def clean_text(text: str) -> str:
    """
    Mirror your notebook preprocessing:
      1) remove newlines and single quotes
      2) remove punctuation
      3) tokenize and remove stopwords
    """
    if not isinstance(text, str):
        text = str(text)

    # 1) remove newlines and single quotes
    text = re.sub(r"[\n']", "", text)

    # 2) remove punctuation
    text = re.sub(f"[{re.escape(string.punctuation)}]", "", text)

    # 3) tokenize and remove stopwords
    tokens = word_tokenize(text)
    filtered = [w for w in tokens if w.lower() not in STOP_WORDS]
    return " ".join(filtered)

def preprocess_text_neural(text: str) -> str:
    """
    Preprocessing for Neural Network model:
      1) lowercase
      2) split words
      3) remove stopwords
    """
    txt = str(text).lower()
    words = txt.split()
    filtered = [w for w in words if w not in stop_words_neural]
    return " ".join(filtered)

# ----------------- Flask app ------------------------------------------------
print("🌟 Initializing Flask application...")
app = Flask(__name__)
CORS(app)  # Enable CORS for all routes
print("🔓 CORS enabled for all routes")

@app.route("/", methods=["GET"])
def home():
    """Health check endpoint"""
    print("🏠 Health check requested")
    logger.debug("Health check endpoint accessed")
    response_data = {
        "message": "AI vs Human Text Classification API",
        "status": "running",
        "models": {
            "logistic_regression": pipe_lr is not None,
            "multinomial_nb": pipe_mnb is not None,
            "sgd_classifier": pipe_sgd is not None,
            "complement_nb": pipe_cnb is not None,
            "bernoulli_nb": pipe_bnb is not None,
            "neural_network": model_neural is not None
        }
    }
    logger.debug(f"Health check response: {response_data}")
    print("✅ Health check complete")
    return jsonify(response_data)

@app.route("/predict", methods=["POST"])
def predict():
    print("🔮 Prediction requested")
    try:
        data = request.get_json(force=True)
    except Exception:
        print("❌ Invalid JSON")
        return jsonify({"error": "invalid JSON"}), 400

    if not data or "text" not in data:
        print("❌ Missing 'text' field")
        return jsonify({"error": "send JSON with 'text' field"}), 400

    raw_text = data["text"]
    if not isinstance(raw_text, str) or raw_text.strip() == "":
        print("❌ Invalid text input")
        return jsonify({"error": "'text' must be a non-empty string"}), 400

    # Check if model is loaded
    if pipe_lr is None and pipe_mnb is None and pipe_sgd is None and pipe_cnb is None and pipe_bnb is None and model_neural is None:
        logger.error("No models loaded - cannot make predictions")
        print("❌ No models loaded")
        return jsonify({"error": "No models loaded"}), 500

    # 1) Preprocess (same steps you used for training)
    print("🧹 Cleaning text...")
    cleaned = clean_text(raw_text)
    logger.debug(f"Original text: {raw_text[:100]}...")
    logger.debug(f"Cleaned text: {cleaned[:100]}...")
    print(f"✨ Text preprocessed: {len(cleaned.split())} words")

    # 2) Predict — pipeline expects preprocessed text if it was trained on preprocessed text
    print("🤖 Running predictions...")
    
    results = {}
    
    # Logistic Regression predictions
    if pipe_lr is not None:
        try:
            probs_lr = pipe_lr.predict_proba([cleaned])[0]   # [prob_class0, prob_class1]
            prob_ai_lr = float(probs_lr[1])                  # class 1 = AI-generated
            label_lr = "Yes" if prob_ai_lr >= 0.5 else "No"
            
            results["logistic_regression"] = {
                "label": label_lr,
                "prob_ai": prob_ai_lr,
                "prob_human": float(probs_lr[0])
            }
            
            logger.info(f"Logistic Regression - Prediction: {label_lr}, Probability: {prob_ai_lr:.4f}")
            emoji_lr = "🤖" if label_lr == "Yes" else "👤"
            print(f"{emoji_lr} Logistic Regression: {label_lr} (AI: {prob_ai_lr:.2%}, Human: {(1-prob_ai_lr):.2%})")
        except Exception as e:
            logger.error(f"Logistic Regression prediction error: {e}")
            print(f"❌ Logistic Regression error: {str(e)}")
            results["logistic_regression"] = {"error": str(e)}
    
    # Multinomial Naive Bayes predictions
    if pipe_mnb is not None:
        try:
            probs_mnb = pipe_mnb.predict_proba([cleaned])[0]   # [prob_class0, prob_class1]
            prob_ai_mnb = float(probs_mnb[1])                  # class 1 = AI-generated
            label_mnb = "Yes" if prob_ai_mnb >= 0.5 else "No"
            
            results["multinomial_nb"] = {
                "label": label_mnb,
                "prob_ai": prob_ai_mnb,
                "prob_human": float(probs_mnb[0])
            }
            
            logger.info(f"Multinomial NB - Prediction: {label_mnb}, Probability: {prob_ai_mnb:.4f}")
            emoji_mnb = "🤖" if label_mnb == "Yes" else "👤"
            print(f"{emoji_mnb} Multinomial NB: {label_mnb} (AI: {prob_ai_mnb:.2%}, Human: {(1-prob_ai_mnb):.2%})")
        except Exception as e:
            logger.error(f"Multinomial NB prediction error: {e}")
            print(f"❌ Multinomial NB error: {str(e)}")
            results["multinomial_nb"] = {"error": str(e)}
    
    # SGD Classifier predictions
    if pipe_sgd is not None:
        try:
            probs_sgd = pipe_sgd.predict_proba([cleaned])[0]   # [prob_class0, prob_class1]
            prob_ai_sgd = float(probs_sgd[1])                  # class 1 = AI-generated
            label_sgd = "Yes" if prob_ai_sgd >= 0.5 else "No"
            
            results["sgd_classifier"] = {
                "label": label_sgd,
                "prob_ai": prob_ai_sgd,
                "prob_human": float(probs_sgd[0])
            }
            
            logger.info(f"SGD Classifier - Prediction: {label_sgd}, Probability: {prob_ai_sgd:.4f}")
            emoji_sgd = "🤖" if label_sgd == "Yes" else "👤"
            print(f"{emoji_sgd} SGD Classifier: {label_sgd} (AI: {prob_ai_sgd:.2%}, Human: {(1-prob_ai_sgd):.2%})")
        except Exception as e:
            logger.error(f"SGD Classifier prediction error: {e}")
            print(f"❌ SGD Classifier error: {str(e)}")
            results["sgd_classifier"] = {"error": str(e)}
    
    # Complement Naive Bayes predictions
    if pipe_cnb is not None:
        try:
            probs_cnb = pipe_cnb.predict_proba([cleaned])[0]   # [prob_class0, prob_class1]
            prob_ai_cnb = float(probs_cnb[1])                  # class 1 = AI-generated
            label_cnb = "Yes" if prob_ai_cnb >= 0.5 else "No"
            
            results["complement_nb"] = {
                "label": label_cnb,
                "prob_ai": prob_ai_cnb,
                "prob_human": float(probs_cnb[0])
            }
            
            logger.info(f"Complement NB - Prediction: {label_cnb}, Probability: {prob_ai_cnb:.4f}")
            emoji_cnb = "🤖" if label_cnb == "Yes" else "👤"
            print(f"{emoji_cnb} Complement NB: {label_cnb} (AI: {prob_ai_cnb:.2%}, Human: {(1-prob_ai_cnb):.2%})")
        except Exception as e:
            logger.error(f"Complement NB prediction error: {e}")
            print(f"❌ Complement NB error: {str(e)}")
            results["complement_nb"] = {"error": str(e)}
    
    # Bernoulli Naive Bayes predictions
    if pipe_bnb is not None:
        try:
            probs_bnb = pipe_bnb.predict_proba([cleaned])[0]   # [prob_class0, prob_class1]
            prob_ai_bnb = float(probs_bnb[1])                  # class 1 = AI-generated
            label_bnb = "Yes" if prob_ai_bnb >= 0.5 else "No"
            
            results["bernoulli_nb"] = {
                "label": label_bnb,
                "prob_ai": prob_ai_bnb,
                "prob_human": float(probs_bnb[0])
            }
            
            logger.info(f"Bernoulli NB - Prediction: {label_bnb}, Probability: {prob_ai_bnb:.4f}")
            emoji_bnb = "🤖" if label_bnb == "Yes" else "👤"
            print(f"{emoji_bnb} Bernoulli NB: {label_bnb} (AI: {prob_ai_bnb:.2%}, Human: {(1-prob_ai_bnb):.2%})")
        except Exception as e:
            logger.error(f"Bernoulli NB prediction error: {e}")
            print(f"❌ Bernoulli NB error: {str(e)}")
            results["bernoulli_nb"] = {"error": str(e)}
    
    # Neural Network (LSTM) predictions
    if model_neural is not None and vectorizer is not None and stop_words_neural is not None:
        try:
            # Preprocess for neural model
            cleaned_neural = preprocess_text_neural(raw_text)
            
            # Vectorize and predict
            ragged = vectorizer(tf.constant([cleaned_neural]))
            padded = ragged.to_tensor(default_value=0)
            probs_neural = model_neural.predict(padded, verbose=0)
            prob_ai_neural = float(probs_neural[0][0])
            label_neural = "Yes" if prob_ai_neural >= 0.5 else "No"
            
            results["neural_network"] = {
                "label": label_neural,
                "prob_ai": prob_ai_neural,
                "prob_human": 1.0 - prob_ai_neural
            }
            
            logger.info(f"Neural Network - Prediction: {label_neural}, Probability: {prob_ai_neural:.4f}")
            emoji_neural = "🤖" if label_neural == "Yes" else "👤"
            print(f"{emoji_neural} Neural Network: {label_neural} (AI: {prob_ai_neural:.2%}, Human: {(1-prob_ai_neural):.2%})")
        except Exception as e:
            logger.error(f"Neural Network prediction error: {e}")
            print(f"❌ Neural Network error: {str(e)}")
            results["neural_network"] = {"error": str(e)}
    
    if not results:
        return jsonify({"error": "All model predictions failed"}), 500
    
    return jsonify(results)


@app.errorhandler(404)
def not_found(error):
    print(f"🚫 404: {request.path} not found")
    logger.warning(f"404 error: Endpoint not found - {request.path}")
    return jsonify({"error": "Endpoint not found"}), 404

@app.errorhandler(405)
def method_not_allowed(error):
    print(f"🚫 405: {request.method} not allowed on {request.path}")
    logger.warning(f"405 error: Method not allowed - {request.method} {request.path}")
    return jsonify({"error": "Method not allowed"}), 405

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("🚀 STARTING FLASK APPLICATION")
    print("=" * 60)
    print(f"📦 Logistic Regression: {'✅ YES' if pipe_lr is not None else '❌ NO'}")
    print(f"📦 Multinomial NB: {'✅ YES' if pipe_mnb is not None else '❌ NO'}")
    print(f"📦 SGD Classifier: {'✅ YES' if pipe_sgd is not None else '❌ NO'}")
    print(f"📦 Complement NB: {'✅ YES' if pipe_cnb is not None else '❌ NO'}")
    print(f"📦 Bernoulli NB: {'✅ YES' if pipe_bnb is not None else '❌ NO'}")
    print(f"📦 Neural Network (LSTM): {'✅ YES' if model_neural is not None else '❌ NO'}")
    port = int(os.environ.get("PORT", 8080))
    print(f"🌐 Server: http://0.0.0.0:{port}")
    print(f"💻 Local: http://localhost:{port}")
    print(f"🔧 Debug mode: OFF")
    print(f"📝 Endpoints:")
    print(f"   - GET  / (health check)")
    print(f"   - POST /predict (text classification)")
    print("=" * 60 + "\n")
    
    logger.info("Starting Flask application")
    logger.info(f"Logistic Regression loaded: {pipe_lr is not None}")
    logger.info(f"Multinomial NB loaded: {pipe_mnb is not None}")
    logger.info(f"SGD Classifier loaded: {pipe_sgd is not None}")
    logger.info(f"Complement NB loaded: {pipe_cnb is not None}")
    logger.info(f"Bernoulli NB loaded: {pipe_bnb is not None}")
    logger.info(f"Neural Network loaded: {model_neural is not None}")
    logger.info(f"Application will run on host=0.0.0.0, port={port}, debug=False")
    print("🎯 Ready to receive requests!\n")
    # for development only; for production use gunicorn/uvicorn
    app.run(host="0.0.0.0", port=port, debug=False)
