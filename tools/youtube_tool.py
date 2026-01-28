from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from langchain.text_splitter import RecursiveCharacterTextSplitter

def get_youtube_transcript():
    video_id = "nfs8NYg7yQM"
    try:
      transcript_list = YouTubeTranscriptApi().fetch(video_id,languages=["en"])
      transcript = "\n\n".join(chunk.text for chunk in transcript_list)
    except TranscriptsDisabled:
      print("No Caption available for this video.")
    return transcript


