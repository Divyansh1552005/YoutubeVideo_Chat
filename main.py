from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.1,
    GOOGLE_API_KEY=None,
)


embedding_model = GoogleGenerativeAIEmbeddings(
    model="models/text-embedding-004",
    GOOGLE_API_KEY=None,
)

# Indexing
# STEP1 - document ingestion 
video_url = input("Enter YouTube video URL: ")


# Extract video ID from different YouTube URL formats
# yo format share krte hai videos tab aata hai ie https://youtu.be/VIDEO_ID
if "youtu.be/" in video_url: 
    video_id = video_url.split("youtu.be/")[1].split("?")[0]
# or standard format https://www.youtube.com/watch?v=VIDEO_ID
elif "v=" in video_url:
    video_id = video_url.split("v=")[1].split("&")[0]
# bekar format
else:
    print("Invalid YouTube URL format")
    exit(1)

print(f"Extracted video ID: {video_id}")


# Fetch transcript
try:
    # First try English, then fallback to available languages
    transcript_api = YouTubeTranscriptApi()
    try:
        transcript_list = transcript_api.fetch(video_id, ['en'])
        print("English transcript fetched successfully.")
    except:
        # Try Hindi if English is not available
        try:
            transcript_list = transcript_api.fetch(video_id, ['hi'])
            print("Hindi transcript fetched successfully.")
        except:
            # Try any available language
            transcript_list = transcript_api.fetch(video_id)
            print("Transcript fetched in available language.")
    
    print(f"Found {len(transcript_list)} transcript segments")
    
    """
    The youtube transcript api fetch returns list of objects like below:
    [
    TranscriptSegment(text="Hello everyone", start=0.0, duration=1.5),
    TranscriptSegment(text="Welcome to the video", start=1.5, duration=2.0),
    TranscriptSegment(text="Let's begin", start=3.5, duration=1.2)
]
    Each has a text property
    """

    # Convert transcript to text
    transcript_text = " ".join([item.text for item in transcript_list])
    print(f"Total transcript length: {len(transcript_text)} characters")
    # print(f"The full text is {transcript_text}")

except TranscriptsDisabled:
    print("Transcripts are disabled for this video.")
    transcript_list = []
    transcript_text = ""
except Exception as e:
    print(f"Error fetching transcript: {e}")
    transcript_list = []
    transcript_text = ""


# STEP2 - text splitting
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
)
chunks = text_splitter.create_documents([transcript_text])


# STEP3 - creating vector store
vector_store = FAISS.from_documents(chunks, embedding_model)
print(vector_store)
# print(vector_store.index_to_docstore_id)




# Retrieval
retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k":3})

# docs = retriever.get_relevant_documents(query)
# print(f"Found {len(docs)} relevant documents")
# for i, doc in enumerate(docs):
#     print(f"Document {i+1} content: {doc.page_content}\n---")   



# Augmentation
prompt = PromptTemplate(
    template="""You are an expert assistant that helps answer questions about YouTube videos based on their transcripts.
    Use the following pieces of context to answer the question at the end.
    If you don't know the answer, just say you don't know. Do not make up answers.
    {context}
    Question: {question}
    Answer:""",    
    input_variables=["context", "question"],
)



# QnA
query = input("Enter your question about the video: ")
retrieved_docs = retriever.invoke(query)
# print(retrieved_docs)

# we need to convert the doc objects to text because the prompt expects text input
# context_texts = "\n\n".join([doc.page_content for doc in retrieved_docs])


# final_prompt = prompt.invoke({
#     "context": context_texts,
#     "question": query,
# })

# Generation 
# response = llm.invoke(final_prompt)
# print("Answer:")
# print(response.content)

# Generation using chains and runnables
# creating a chain 
def format_docs(retrieved_docs):
  context_text = "\n\n".join(doc.page_content for doc in retrieved_docs)
  return context_text



parallel_chain = RunnableParallel({
    "context" : retriever | RunnableLambda(format_docs),
    "question": RunnablePassthrough(),
})

parser = StrOutputParser()

main_chain = parallel_chain | prompt | llm | parser

result = main_chain.invoke(query)
print("Answer from chain:", result)

