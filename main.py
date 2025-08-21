import os
import time
import random
from flask import Flask, request, jsonify
from flask_cors import CORS
from werkzeug.utils import secure_filename
from dotenv import load_dotenv
from google import genai
from google.genai import types
import logging
import json
from downsample import downsample_video_for_gemini
# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()
GEMINI_API_KEY = os.getenv('GEMINI_API_KEY')

if not GEMINI_API_KEY:
    logger.error("GEMINI_API_KEY not found in environment variables")
    raise ValueError("GEMINI_API_KEY is required")

try:
    client = genai.Client(api_key=GEMINI_API_KEY)
except Exception as e:
    logger.error(f"Failed to initialize Gemini client: {str(e)}")
    raise

app = Flask(__name__)
CORS(app, resources={r"/api/*": {"origins": "http://localhost:5173"}})

# Configuration
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'mp4', 'mov', 'avi', 'webm'}
MAX_FILE_SIZE = 500 * 1024 * 1024  # 50MB in bytes

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_FILE_SIZE

# Function to check if file extension is allowed
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

from pydantic import BaseModel

# prompt = f"""Act as an expert academic assistant and learning strategist. Your task is to analyze the provided video lecture and generate a structured set of study notes for a student.

# Please process the entire video and provide a response organized into the following four distinct sections:

# **1. Comprehensive Summary:**
# - Create a concise yet detailed summary of the core topics and concepts presented in the lecture.
# - Structure the summary logically, following the flow of the lesson. Use bullet points for key sub-topics to enhance readability.

# **2. Key Concepts & Emphasized Points:**
# - Identify and highlight the most critical information that the instructor emphasized.
# - Pay close attention to cues such as:
#   - Direct statements like "this is important," "remember this," or "this will be on the exam."
#   - Concepts that are repeated multiple times.
#   - Topics where the instructor's tone of voice becomes more deliberate or passionate.
#   - Ideas written on a whiteboard or pointed to on a slide for an extended period.
# - List these key points clearly, perhaps with a brief explanation of why they are important.

# **3. Potential Sticking Points for Learners:**
# - Proactively identify 2-3 concepts or sections in the video that students are most likely to find confusing, difficult, or counter-intuitive.
# - For each point, briefly explain *why* it might be challenging (e.g., "This concept involves abstract mathematics," or "This part of the process seems to contradict the earlier rule").
# - Offer a simple clarification or a tip to help understand it better.

# **4. Practice Problems & Exercises:**
# - Design 3-4 practice questions or exercises based on the material covered in the video.
# - The questions should test the understanding of the key concepts you identified.
# - Ensure the exercises require applying the knowledge, not just recalling it (e.g., include a mix of conceptual questions and practical problems).
# **5. Answer in Persian**
# """

num_pairs = 5

prompts = {
    "notes_ai": {
        "concise_summary": """
            As an expert academic assistant, your task is to generate a concise and accurate summary of the following educational material.
            Focus only on the main ideas, key findings, and essential concepts for a student to review.
            The output MUST be in the Persian language.

        """,
        "enriched_version": """
            You are an AI-powered teaching assistant. Your goal is to create an enriched and comprehensive educational note from the provided text.
            Follow these steps:
            1.  Identify and explain key concepts in simple terms.
            2.  Use your own knowledge to add supplementary information, examples, and analogies.
            3.  Structure the output logically for better understanding.
            The final output MUST be written entirely in the Persian language.

        """,
        "detailed_notes": """
            Your task is to act as a diligent notetaker and convert the following educational content into a detailed and well-structured set of study notes.
            Do not omit any information. Restructure the content using clear headings, subheadings, and bullet points. Bold key terms.
            The entire output MUST be in the Persian language.

        """,
        "full_transcript": """
            Generate a clean, accurate, and verbatim transcript of the provided content.
            The output MUST be in the Persian language.

        """
    },
    "flash_cards": {
        "standard_qa": """
            You are an expert learning assistant. Based on the provided text, create a JSON object containing a list of flashcards.
            Identify the most important key concepts, definitions, and facts.
            The output MUST be a valid JSON object with a key "flashcards", which is a list of objects. Each object must have two keys: "front" (the question or term) and "back" (the answer or definition).
            The entire JSON output MUST be in the Persian language.

        """
    },
    "fetch_quizzes": {
        "open_answer": """
            Act as an expert educator. Based on the provided text, generate a JSON object containing a list of {num_questions} open-ended questions.
            For each question, also provide a concise, ideal answer.
            The output MUST be a valid JSON object with a key "questions", which is a list of objects. Each object must have "question" and "ideal_answer" keys.
            The entire JSON output MUST be in the Persian language.

        """,
        "multiple_choice": """
            Act as a test creator. Based on the provided text, generate a JSON object containing a list of {num_questions} multiple-choice questions.
            Each question must have 4 options (1 correct, 3 plausible distractors).
            The output MUST be a valid JSON object with a key "questions", which is a list of objects. Each object must have "question", "options" (a list of 4 strings), and "correct_answer" keys.
            The entire JSON output MUST be in the Persian language.

        """,
        "cloze_question": """
            Act as a curriculum designer. Based on the provided text, generate a JSON object containing a list of {num_questions} cloze (fill-in-the-blank) questions.
            The output MUST be a valid JSON object with a key "questions", which is a list of objects. Each object must have "sentence_with_blank" (using "___") and "missing_word" keys.
            The entire JSON output MUST be in the Persian language.

        """
    },
    "match_games": {
        "term_definition": """
            Create a matching game from the provided text.
            Identify {num_pairs} key terms and their corresponding definitions.
            The output MUST be a valid JSON object with two keys: "terms" (a list of strings) and "definitions" (a list of strings). The lists must be in the correct corresponding order.
            The entire JSON output MUST be in the Persian language.

        """
    },
    "practice_tests": {
        "mixed_questions": """
            Act as a teacher creating a practice test. Based on the provided text, generate a comprehensive test with a mix of {num_questions} questions.
            Include multiple-choice, open-ended, and true/false questions.
            The output MUST be a valid JSON object with a key "test_questions", which is a list of objects. Each object must have "question_type", "question", and "answer" keys.
            The entire JSON output MUST be in the Persian language.

        """
    }
}

def analyze_voice(audio_file_path, feature, strategy):
    """
    Analyzes an audio file using Gemini based on a specified feature.

    Args:
        client: The initialized Gemini client.
        audio_file_path (str): The local path to the audio file.
        feature (str): The key for the desired prompt (e.g., 'transcript', 'create_flashcards').

    Returns:
        str: The generated text content from the model, or an error message.
    """
    # 1. Select the correct prompt from our dictionary
    prompt = prompts.get(feature).get(strategy)
    
    if not prompt:
        return "Error: Invalid feature provided."

    try:
        # 2. Upload the audio file to the API
        print(f"Uploading file: {audio_file_path}...")
        audio_file = client.files.upload(file=audio_file_path)
        print("File uploaded successfully.")

        # 3. Send the prompt and file to the model
        print(f"Generating content with feature: '{feature}'...")
        response = client.models.generate_content(
            model='models/gemini-1.5-flash', # Or your preferred model
            contents=[prompt, audio_file]
        )
        print("Content generated.")
        
        # 4. Return the model's text response
        return response.text

    except Exception as e:
        # It's good practice to handle potential errors
        return f"An error occurred: {e}"

def video_analysis(video_path, feature, strategy):
    """
    Analyze video using Gemini API with proper error handling
    """
    try:
        # <<< ADDED PRINT >>>
        print("--> [GEMINI_ANALYSIS] Starting analysis.")

        # Check if file exists
        if not os.path.exists(video_path):
            raise FileNotFoundError("Video file not found")

        # Check file size
        file_size = os.path.getsize(video_path)
        if file_size > MAX_FILE_SIZE:
            raise ValueError(f"File size exceeds maximum limit of {MAX_FILE_SIZE/1024/1024}MB")

        # Read video file
        try:
            # <<< ADDED PRINT >>>
            print(f"--> [GEMINI_ANALYSIS] Reading video file: {video_path}")
            with open(video_path, 'rb') as video_file:
                video_bytes = video_file.read()
            # <<< ADDED PRINT >>>
            print("--> [GEMINI_ANALYSIS] Video file read into memory.")
        except IOError as e:
            raise IOError(f"Error reading video file: {str(e)}")

        try:
            # <<< ADDED PRINT >>>
            print("--> [GEMINI_ANALYSIS] Sending request to Gemini API... (This may take a while)")
            prompt = prompts[feature].get(strategy)
            # Call Gemini API #gemini-1.5-flash-latest gemini-1.0-pro
            response = client.models.generate_content(
                model='models/gemini-2.0-flash',
                contents=types.Content(
                    parts=[
                        types.Part(text=prompt),
                        types.Part(
                            inline_data=types.Blob(data=video_bytes, mime_type='video/mp4')
                        )
                    ]
                ),

            )
            
            # Log successful API call
            logger.info("Successfully called Gemini API")
            # <<< ADDED PRINT >>>
            print("--> [GEMINI_ANALYSIS] Successfully received response from Gemini API.")
            # print(response.text) # Optional: uncomment to see the raw response here


        except Exception as e:
            logger.error(f"Gemini API error: {str(e)}")
            raise RuntimeError(f"Error processing video with Gemini API: {str(e)}")

    except Exception as e:
        logger.error(f"Error in video_analysis: {str(e)}")
        # <<< ADDED PRINT >>>
        print(f"!!! ERROR in video_analysis: {str(e)}")
        raise

    finally:
        # Clean up the video file
        try:
            if os.path.exists(video_path):
                os.remove(video_path)
                logger.info(f"Successfully removed temporary file: {video_path}")
                # <<< ADDED PRINT >>>
                print(f"--> [GEMINI_ANALYSIS] Cleaned up temporary file: {video_path}")
        except Exception as e:
            logger.error(f"Error removing temporary file {video_path}: {str(e)}")
            # <<< ADDED PRINT >>>
            print(f"!!! ERROR removing temporary file {video_path}: {str(e)}")
    return response

@app.route('/api/upload-video', methods=['POST'])
def upload_file():
    # <<< ADDED PRINT >>>
    print("\n\n--- NEW REQUEST RECEIVED AT /api/upload ---")
    file_path = None # Initialize file_path to None
    try:
        # Check if a file was uploaded
        if 'video' not in request.files:
            # <<< ADDED PRINT >>>
            print("!!! ERROR: 'video' part not in request files.")
            return jsonify({"error": "هیچ فایلی ارسال نشده است"}), 400
            
        file = request.files['video']
        feature = request.form.get('feature')
        strategy = request.form.get('strategy')
        # Check if a file was selected
        if file.filename == '':
            # <<< ADDED PRINT >>>
            print("!!! ERROR: No file selected (filename is empty).")
            return jsonify({"error": "هیچ فایلی انتخاب نشده است"}), 400
            
        # <<< ADDED PRINT >>>
        print(f"[STEP 1] Received file: '{file.filename}'")

        # Check if the file type is allowed
        if not allowed_file(file.filename):
            # <<< ADDED PRINT >>>
            print(f"!!! ERROR: File type not allowed: '{file.filename.rsplit('.', 1)[1].lower()}'")
            return jsonify({"error": "فرمت فایل مجاز نیست"}), 400

        # Check file size before saving
        # Note: The werkzeug/flask layer (app.config['MAX_CONTENT_LENGTH']) will
        # often catch this first and raise a 413 error automatically.
        # This is a good secondary check.
        file.seek(0, os.SEEK_END)
        file_length = file.tell()
        if file_length > MAX_FILE_SIZE:
            # <<< ADDED PRINT >>>
            print(f"!!! ERROR: File size ({file_length} bytes) exceeds limit of {MAX_FILE_SIZE} bytes.")
            return jsonify({"error": f"حجم فایل باید کمتر از {MAX_FILE_SIZE/1024/1024} مگابایت باشد"}), 400
        file.seek(0)  # Reset file pointer after reading its length
            
        try:
            # Save the file
            filename = secure_filename(file.filename)
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(file_path)
            logger.info(f"File saved successfully: {file_path}")
            # <<< ADDED PRINT >>>
            print(f"[STEP 2] File saved to temporary location: '{file_path}'")
            new_path = downsample_video_for_gemini(file_path, fps=1, cleanup_original=False)

            # Process the video
            try:
                # <<< ADDED PRINT >>>
                print("[STEP 3] Handing off file to video_analysis function.")
                result = video_analysis(new_path, feature, strategy)
                
                # <<< ADDED PRINT >>>
                print("[STEP 4] Analysis complete. Preparing to send response.")
                return  result.text, 200

            except ValueError as e:
                # <<< ADDED PRINT >>>
                print(f"!!! VALIDATION ERROR during analysis: {str(e)}")
                return jsonify({"error": f"خطای اعتبارسنجی: {str(e)}"}), 400
            except RuntimeError as e:
                # <<< ADDED PRINT >>>
                print(f"!!! RUNTIME ERROR during analysis: {str(e)}")
                return jsonify({"error": f"خطا در پردازش ویدئو: {str(e)}"}), 500
            
        except Exception as e:
            logger.error(f"Error saving file: {str(e)}")
            # <<< ADDED PRINT >>>
            print(f"!!! ERROR saving file: {str(e)}")
            return jsonify({"error": f"خطا در ذخیره فایل: {str(e)}"}), 500
            
    except Exception as e:
        logger.error(f"Unexpected error in upload_file: {str(e)}")
        # <<< ADDED PRINT >>>
        print(f"!!! UNEXPECTED ERROR in upload_file: {str(e)}")
        return jsonify({"error": f"خطای غیرمنتظره: {str(e)}"}), 500
    
ALLOWED_AUDIO_EXTENSIONS = {'mp3', 'wav', 'm4a', 'flac', 'ogg'}

def allowed_audio_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_AUDIO_EXTENSIONS


@app.route('/api/upload-voice', methods=['POST'])
def upload_voice():
    print("\n\n--- NEW REQUEST RECEIVED AT /api/upload-voice ---")
    file_path = None  # Initialize file_path to None
    try:
        # Check if the 'voice' file part is in the request
        if 'voice' not in request.files:
            print("!!! ERROR: 'voice' part not in request files.")
            return jsonify({"error": "هیچ فایل صوتی ارسال نشده است"}), 400

        file = request.files['voice']
        feature = request.form.get('feature') # e.g., 'transcript', 'create_flashcards'
        strategy = request.form.get('strategy')
        # Check if a file was selected
        if file.filename == '':
            print("!!! ERROR: No file selected (filename is empty).")
            return jsonify({"error": "هیچ فایلی انتخاب نشده است"}), 400

        print(f"[STEP 1] Received file: '{file.filename}'")

        # Check if the file type is allowed
        if not allowed_audio_file(file.filename):
            print(f"!!! ERROR: File type not allowed: '{file.filename.rsplit('.', 1)[1].lower()}'")
            return jsonify({"error": "فرمت فایل صوتی مجاز نیست"}), 400

        # Check file size before saving
        file.seek(0, os.SEEK_END)
        file_length = file.tell()
        if file_length > MAX_FILE_SIZE: # Assuming you use the same max size
            print(f"!!! ERROR: File size ({file_length} bytes) exceeds limit of {MAX_FILE_SIZE} bytes.")
            return jsonify({"error": f"حجم فایل باید کمتر از {MAX_FILE_SIZE/1024/1024} مگابایت باشد"}), 400
        file.seek(0)

        # Save the file temporarily
        filename = secure_filename(file.filename)
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(file_path)
        logger.info(f"Audio file saved successfully: {file_path}")
        print(f"[STEP 2] Audio file saved to temporary location: '{file_path}'")

        # Process the voice file
        print("[STEP 3] Handing off file to analyze_voice function.")
        # We assume analyze_voice returns the text result directly
        result_text = analyze_voice(file_path, feature, strategy)
        
        print("[STEP 4] Analysis complete. Preparing to send response.")
        # Check if the analysis function returned an error message
        if result_text.startswith("Error:"):
             print(f"!!! ANALYSIS ERROR: {result_text}")
             return jsonify({"error": result_text}), 500

        return jsonify({"result": result_text}), 200

    except Exception as e:
        logger.error(f"An unexpected error occurred in /upload-voice: {str(e)}")
        print(f"!!! UNEXPECTED ERROR: {str(e)}")
        return jsonify({"error": f"یک خطای پیش‌بینی نشده رخ داد: {str(e)}"}), 500
        
    finally:
        # This block will run whether the try block succeeds or fails
        if file_path and os.path.exists(file_path):
            try:
                os.remove(file_path)
                print(f"[CLEANUP] Deleted temporary file: '{file_path}'")
            except OSError as e:
                logger.error(f"Error removing file {file_path}: {e}")
                print(f"!!! ERROR during cleanup, could not delete file: '{file_path}'")

if __name__ == '__main__':
    # Create uploads directory if it doesn't exist
    try:
        os.makedirs(UPLOAD_FOLDER, exist_ok=True)
        logger.info(f"Created uploads directory: {UPLOAD_FOLDER}")
    except Exception as e:
        logger.error(f"Error creating uploads directory: {str(e)}")
        raise

    app.run(debug=True, port=5000)