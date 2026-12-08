
import os
import re
import requests
import streamlit as st

from dotenv import load_dotenv
from google import genai
from google.genai import types


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Nova AI",
    page_icon="✨",
    layout="wide"
)


# ==================================================
# 2. API CONFIGURATION
# ==================================================

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    st.error("GEMINI_API_KEY not found. Please check your .env file.")
    st.stop()

client = genai.Client(api_key=api_key)

# Models can be changed using your .env file
CHAT_MODEL = os.getenv(
    "GEMINI_CHAT_MODEL",
    "gemini-3.5-flash-lite"
)

IMAGE_MODEL = os.getenv(
    "GEMINI_IMAGE_MODEL",
    "gemini-2.5-flash-image"
)


# ==================================================
# 3. LIGHT THEME
# ==================================================

st.markdown("""
<style>

.stApp {
    background-color: #f7f9fc;
    color: #202124;
}

.block-container {
    max-width: 1100px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1, h2, h3 {
    color: #202124;
}

[data-testid="stSidebar"] {
    background-color: #ffffff;
    border-right: 1px solid #e5e7eb;
}

.stChatMessage {
    background-color: #ffffff;
    border: 1px solid #e8eaf0;
    border-radius: 14px;
    padding: 12px;
}

.stButton > button {
    border-radius: 10px;
    border: 1px solid #d8deea;
    padding: 8px 16px;
}

.stButton > button:hover {
    border-color: #7c83fd;
    color: #555bdc;
}

[data-testid="stChatInput"] {
    border-radius: 14px;
}

.nova-status {
    background: #ffffff;
    border: 1px solid #e5e7eb;
    padding: 14px;
    border-radius: 12px;
    margin-bottom: 15px;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# 4. SESSION STATE
# ==================================================

defaults = {
    "messages": [],
    "uploaded_image": None,
    "uploaded_image_mime": None,
    "pending_prompt": None
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ==================================================
# 5. IMAGE SEARCH FUNCTION
# ==================================================

def search_images(query, limit=8):

    url = "https://commons.wikimedia.org/w/api.php"

    headers = {
        "User-Agent": "NovaAI/1.0 (image search)"
    }

    search_queries = [
        query,
        f"filetype:bitmap {query}"
    ]

    for search_query in search_queries:

        params = {
            "action": "query",
            "generator": "search",
            "gsrsearch": search_query,
            "gsrnamespace": 6,
            "gsrlimit": limit,
            "prop": "imageinfo",
            "iiprop": "url|extmetadata",
            "iiurlwidth": 1000,
            "format": "json"
        }

        try:

            response = requests.get(
                url,
                params=params,
                headers=headers,
                timeout=30
            )

            response.raise_for_status()

            data = response.json()

            pages = data.get(
                "query", {}
            ).get(
                "pages", {}
            )

            results = []

            for page in pages.values():

                image_info = page.get(
                    "imageinfo", []
                )

                if not image_info:
                    continue

                info = image_info[0]

                image_url = (
                    info.get("thumburl")
                    or info.get("url")
                )

                if not image_url:
                    continue

                metadata = info.get(
                    "extmetadata", {}
                )

                license_name = metadata.get(
                    "LicenseShortName", {}
                ).get(
                    "value",
                    "License information unavailable"
                )

                results.append({
                    "title": page.get(
                        "title", "Image"
                    ),
                    "url": image_url,
                    "source": info.get(
                        "descriptionurl", ""
                    ),
                    "license": license_name
                })

            if results:
                return results

        except requests.exceptions.RequestException as error:

            st.error(
                f"Image search connection error: {error}"
            )
            return []

        except Exception as error:

            st.error(
                f"Image search error: {error}"
            )
            return []

    return []


# ==================================================
# 6. DETECT IMAGE SEARCH REQUESTS
# ==================================================

def extract_image_query(prompt):

    patterns = [

        r"(?:show\s+me|find\s+me|get\s+me|search\s+for|display|find|show)\s+(?:some\s+)?(?:a\s+)?(?:pictures?|photos?|images?)\s+(?:of|for)\s+(.+)",

        r"(?:pictures?|photos?|images?)\s+(?:of|for)\s+(.+)",

        r"(?:show|display)\s+(.+?)\s+(?:pictures?|photos?|images?)"

    ]

    for pattern in patterns:

        match = re.search(
            pattern,
            prompt,
            re.IGNORECASE
        )

        if match:

            query = match.group(1).strip(
                " ?.!,"
            )

            if query:
                return query

    return None


# ==================================================
# 7. BUILD CHAT HISTORY
# ==================================================

def build_chat_history(messages):

    history = []

    for msg in messages:

        parts = []

        image_data = msg.get("image")

        if image_data:

            parts.append(
                types.Part.from_bytes(
                    data=image_data,
                    mime_type=(
                        msg.get("image_mime")
                        or "image/jpeg"
                    )
                )
            )

        message_text = msg.get(
            "content", ""
        )

        if message_text:

            parts.append(
                types.Part.from_text(
                    text=message_text
                )
            )

        if parts:

            history.append(
                types.Content(
                    role=msg["role"],
                    parts=parts
                )
            )

    return history


# ==================================================
# 8. GEMINI RESPONSE
# ==================================================

def get_ai_response(messages, use_search=False):

    try:

        history = build_chat_history(messages)

        config_args = {
            "temperature": 0.7
        }

        if use_search:

            config_args["tools"] = [
                types.Tool(
                    google_search=types.GoogleSearch()
                )
            ]

        response = client.models.generate_content(
            model=CHAT_MODEL,
            contents=history,
            config=types.GenerateContentConfig(
                **config_args
            )
        )

        return (
            response.text
            or "I couldn't generate a response."
        )

    except Exception as error:

        return (
            "⚠️ Something went wrong while contacting Gemini.\n\n"
            f"Error: {error}"
        )


# ==================================================
# 9. DISPLAY IMAGE RESULTS
# ==================================================

def display_image_results(images):

    if not images:

        st.warning(
            "No images found. Try another search term."
        )

        return

    st.success(
        f"Found {len(images)} images!"
    )

    columns = st.columns(2)

    for index, img in enumerate(images):

        with columns[index % 2]:

            st.image(
                img["url"],
                caption=img["title"],
                use_container_width=True
            )

            st.caption(
                f"License: {img['license']}"
            )

            if img["source"]:

                st.markdown(
                    f"[View original image]({img['source']})"
                )


# ==================================================
# 10. SIDEBAR
# ==================================================

with st.sidebar:

    st.title("✨ Nova AI")

    st.caption(
        "Your intelligent AI assistant"
    )

    st.divider()

    # IMAGE UPLOAD

    st.subheader("🖼️ Image Upload")

    uploaded_file = st.file_uploader(
        "Upload an image",
        type=["png", "jpg", "jpeg", "webp"],
        key="nova_image_upload"
    )

    if uploaded_file is not None:

        st.session_state.uploaded_image = (
            uploaded_file.getvalue()
        )

        st.session_state.uploaded_image_mime = (
            uploaded_file.type or "image/jpeg"
        )

    if st.session_state.uploaded_image:

        st.success(
            "Image ready to attach!"
        )

        st.image(
            st.session_state.uploaded_image,
            caption="Your uploaded image",
            use_container_width=True
        )

        if st.button(
            "Remove Uploaded Image",
            use_container_width=True
        ):

            st.session_state.uploaded_image = None
            st.session_state.uploaded_image_mime = None

            st.rerun()

    st.divider()

    # GOOGLE SEARCH

    st.subheader("🌐 Live Web Search")

    live_search = st.toggle(
        "Enable Google Search",
        value=False
    )

    st.caption(
        "Google Search may use additional API quota."
    )

    st.divider()

    # CHAT SETTINGS

    st.subheader("⚙️ Chat Settings")

    if st.button(
        "🗑️ Clear Conversation",
        use_container_width=True
    ):

        st.session_state.messages = []
        st.rerun()

    st.divider()

    st.caption(
        "Nova AI | Powered by Gemini"
    )


# ==================================================
# 11. MAIN HEADER AND INTERFACE TEST
# ==================================================

st.title("✨ Nova AI")

st.markdown(
    "Your intelligent assistant. Ask, explore and discover."
)

# Visible test message
st.markdown(
    """
    <div class="nova-status">
        ✨ <b>Nova AI interface is working!</b><br>
        Chat, image search, image upload and AI tools are ready.
    </div>
    """,
    unsafe_allow_html=True
)

st.divider()


# ==================================================
# 12. DISPLAY CHAT HISTORY
# ==================================================

for message in st.session_state.messages:

    role = (
        "assistant"
        if message["role"] == "model"
        else "user"
    )

    with st.chat_message(role):

        if message.get("content"):

            st.markdown(
                message["content"]
            )

        if message.get("image"):

            st.image(
                message["image"],
                caption="Uploaded image",
                use_container_width=True
            )

        if message.get("image_results"):

            display_image_results(
                message["image_results"]
            )


# ==================================================
# 13. WELCOME SCREEN
# ==================================================

if len(st.session_state.messages) == 0:

    st.markdown(
        "### 👋 Welcome to Nova AI!"
    )

    st.write(
        "What would you like to explore today?"
    )

    col1, col2 = st.columns(2)

    with col1:

        if st.button(
            "💡 Explain Artificial Intelligence",
            use_container_width=True
        ):

            st.session_state.pending_prompt = (
                "Explain Artificial Intelligence in simple words."
            )

            st.rerun()

        if st.button(
            "🌍 Today's World News",
            use_container_width=True
        ):

            st.session_state.pending_prompt = (
                "Tell me about the latest important world news."
            )

            st.rerun()

    with col2:

        if st.button(
            "💻 Help me with Python",
            use_container_width=True
        ):

            st.session_state.pending_prompt = (
                "Teach me Python programming."
            )

            st.rerun()

        if st.button(
            "🚀 Technology Updates",
            use_container_width=True
        ):

            st.session_state.pending_prompt = (
                "Tell me about recent technology developments."
            )

            st.rerun()


# ==================================================
# 14. CHAT INPUT
# ==================================================

typed_prompt = st.chat_input(
    "Message Nova AI..."
)

prompt = typed_prompt

if st.session_state.pending_prompt:

    prompt = st.session_state.pending_prompt

    st.session_state.pending_prompt = None


if prompt:

    image_query = extract_image_query(prompt)

    # ----------------------------------------------
    # IMAGE SEARCH
    # ----------------------------------------------

    if image_query:

        user_message = {
            "role": "user",
            "content": prompt
        }

        st.session_state.messages.append(
            user_message
        )

        with st.chat_message("user"):

            st.markdown(prompt)

        with st.chat_message("assistant"):

            with st.spinner(
                "Nova is finding pictures..."
            ):

                images = search_images(
                    image_query,
                    limit=8
                )

                display_image_results(images)

                answer = (
                    f"Here are some pictures of {image_query}!"
                    if images
                    else (
                        f"Sorry, I couldn't find images of "
                        f"{image_query} on Wikimedia Commons."
                    )
                )

        st.session_state.messages.append({
            "role": "model",
            "content": answer,
            "image_results": images
        })

        st.rerun()

    # ----------------------------------------------
    # NORMAL TEXT CHAT
    # ----------------------------------------------

    else:

        attached_image = (
            st.session_state.uploaded_image
        )

        attached_mime = (
            st.session_state.uploaded_image_mime
        )

        user_message = {
            "role": "user",
            "content": prompt,
            "image": attached_image,
            "image_mime": attached_mime
        }

        st.session_state.messages.append(
            user_message
        )

        with st.chat_message("user"):

            st.markdown(prompt)

            if attached_image:

                st.image(
                    attached_image,
                    use_container_width=True
                )

        with st.chat_message("assistant"):

            with st.spinner(
                "Nova is thinking..."
            ):

                answer = get_ai_response(
                    st.session_state.messages,
                    use_search=live_search
                )

            st.markdown(answer)

        st.session_state.messages.append({
            "role": "model",
            "content": answer
        })

        if attached_image:

            st.session_state.uploaded_image = None
            st.session_state.uploaded_image_mime = None

        st.rerun()


# ==================================================
# 15. IMAGE ANALYSIS
# ==================================================

if st.session_state.uploaded_image:

    st.divider()

    if st.button(
        "🔍 Analyze Uploaded Image",
        use_container_width=True
    ):

        image_message = {
            "role": "user",
            "content": (
                "Analyze this image carefully. "
                "Describe the objects, details and visible text."
            ),
            "image": st.session_state.uploaded_image,
            "image_mime": st.session_state.uploaded_image_mime
        }

        st.session_state.messages.append(
            image_message
        )

        with st.chat_message("user"):

            st.markdown(
                image_message["content"]
            )

            st.image(
                image_message["image"],
                use_container_width=True
            )

        with st.chat_message("assistant"):

            with st.spinner(
                "Nova is analyzing your image..."
            ):

                answer = get_ai_response(
                    st.session_state.messages,
                    use_search=live_search
                )

            st.markdown(answer)

        st.session_state.messages.append({
            "role": "model",
            "content": answer
        })

        st.session_state.uploaded_image = None
        st.session_state.uploaded_image_mime = None

        st.rerun()


# ==================================================
# 16. AI IMAGE GENERATOR
# ==================================================

st.divider()

st.subheader("🎨 AI Image Generator")

st.write(
    "Describe an image and Nova AI will try to create it."
)

image_prompt = st.text_input(
    "Describe the image you want to generate",
    placeholder="A futuristic city with flying cars at sunset"
)

if st.button(
    "✨ Generate Image",
    use_container_width=True
):

    if not image_prompt.strip():

        st.warning(
            "Please enter an image description."
        )

    else:

        try:

            with st.spinner(
                "Nova is creating your image..."
            ):

                image_response = client.models.generate_content(
                    model=IMAGE_MODEL,
                    contents=image_prompt.strip(),
                    config=types.GenerateContentConfig(
                        response_modalities=["TEXT", "IMAGE"]
                    )
                )

            image_found = False

            if image_response.candidates:

                for candidate in image_response.candidates:

                    if not candidate.content:
                        continue

                    for part in candidate.content.parts:

                        if part.text:

                            st.write(part.text)

                        if (
                            part.inline_data
                            and part.inline_data.data
                        ):

                            image_bytes = (
                                part.inline_data.data
                            )

                            mime_type = (
                                part.inline_data.mime_type
                                or "image/png"
                            )

                            st.success(
                                "Image generated successfully!"
                            )

                            st.image(
                                image_bytes,
                                caption=image_prompt,
                                use_container_width=True
                            )

                            extension = (
                                "jpg"
                                if "jpeg" in mime_type
                                else "png"
                            )

                            st.download_button(
                                "⬇️ Download Image",
                                data=image_bytes,
                                file_name=f"nova_generated_image.{extension}",
                                mime=mime_type,
                                use_container_width=True
                            )

                            image_found = True

            if not image_found:

                st.warning(
                    "The model did not return an image. "
                    "Check image model access and quota."
                )

        except Exception as error:

            st.error(
                "Image generation failed. "
                "Your text chatbot can still work normally."
            )

            st.code(str(error))


# ==================================================
# 17. FOOTER
# ==================================================

st.divider()

st.markdown(
    """
    <center>
        ✨ Nova AI | Built with Python and Google Gemini
    </center>
    """,
    unsafe_allow_html=True
)
