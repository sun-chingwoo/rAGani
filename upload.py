from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.embeddings import Embeddings
from langchain_community.vectorstores import Chroma

from dotenv import load_dotenv
import os
load_dotenv()

from google import genai
from google.genai import types
client = genai.Client(api_key=os.getenv("GAK"))

import shutil
import time

CHROMA_PATH = "chroma"

text="""# Episode 1: I'm Luffy! The Man Who Will Become the Pirate King!

## Metadata
- Kanji: 俺はルフィ！海賊王になる男だ！
- Romaji: Ore wa Rufi! Kaizoku Ō ni naru Otoko da!
- Airdate: October 20, 1999
- Remaster Airdate: April 7, 2012
- Opening: "We Are!"
- Ending: "Memories"
- Season/Piece: 1 / 1
- Arc: Romance Dawn Arc (East Blue Saga)

## Short Summary
Luffy is found floating at sea by a cruise ship. After repelling an invasion by the Alvida Pirates, he meets a new ally, their chore boy Koby.

## Long Summary
Luffy is cast at sea in a barrel. Sailors on a passing cruise ship retrieve the barrel, but the ship is attacked with cannon fire by a nearby pirate ship, led by Alvida. The barrel is sent rolling into the kitchen. Once the cruise ship's sails have been destroyed, the Alvida Pirates board the ship to plunder its goods, and Alvida also forces one of her chore boys, Koby, to board the ship. Meanwhile, a girl takes advantage of the opportunity and sneaks aboard the Alvida Pirates' ship to steal its treasures.

Koby and other pirates notice the barrel in the kitchen and find Luffy inside, who was sleeping. After Luffy defeats the hostile pirates, he goes with Koby to the pantry to eat the stored food. Luffy explains that he set sail to begin his pirating career, but his dinghy was destroyed by a whirlpool and he was left trapped at sea in a barrel. Koby explains that he was riding on a rowboat, but was kidnapped by the Alvida Pirates and forced to become a chore boy. He explains his desires to escape the Alvida Pirates some day and join the Marines.

Alvida is informed of Luffy's presence, and, out of suspicion that he could be a bounty hunter, confronts him and Koby in the pantry. This triggers a battle on the ship, but Luffy defeats the pirates. Although Alvida is armed with a large spiked club, her attacks are rendered ineffective, as Luffy ate a Devil Fruit, granting him a superhuman ability that gives his body rubber-like properties. Using a Gomu Gomu no Pistol attack, Luffy defeats Alvida, sending her flying off the ship and into the sea.

Having concluded the battle, Luffy boards a dinghy with Koby to continue his travels, catching a glimpse of the female burglar who was also departing the ship on her own dinghy. Luffy aims towards the Grand Line to search for the One Piece treasure but first looks to recruit the infamous Pirate Hunter Roronoa Zoro into his crew.

## Characters in Order of Appearance
- Gol D. Roger (flashback)
- Shiro
- Tomeo
- Nami
- Alvida
- Koby
- Heppoko
- Peppoko
- Poppoko
- Monkey D. Luffy
- Roronoa Zoro

## Anime Notes
- This and the second episode use a unique end card that spells "Continued" (つづく) in standard Japanese; replaced by the "To Be Continued" card from Episode 3 onward. This card is not kept in Funimation's home releases.
- In the special edition print, the end card is stretched to fit 16:9 aspect ratio.
- The first set of eyecatchers premiered in this episode, both featuring Luffy set to different music; the music from the first eyecatcher became Zoro's theme.
- This is the first episode of the Romance Dawn Arc and the East Blue Saga as a whole.
- In the manga, the setting was on an island; in the anime, it was on the Lady Mary.
- Nami appeared in this episode, while she does not appear in the manga until Chapter 8.
- A scene is added showing Luffy and Koby in the cellar eating apples (not in the manga).
- In the manga, Koby shows Luffy a boat he built over 2 years to escape Alvida; this is not shown in the anime.
- In the manga, Alvida and her crew seriously discuss whether Koby hired Roronoa Zoro to attack them; the anime simplifies this to Alvida mistaking Luffy for a bounty hunter.
- Pandaman makes his first anime appearance in this episode's theme song.
- This episode is not based on Chapter 1 (covered later in Episode 4); it's based on material from Chapter 2."""

def create_chunks(text):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=100)
    texts = text_splitter.split_text(text)
    return texts

# --- Adapter so Chroma can call Gemini embeddings ---

class GeminiEmbeddings(Embeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        embeddings = []
        for i, text in enumerate(texts):
            for attempt in range(3):  # retry up to 3 times per chunk
                try:
                    result = client.models.embed_content(
                        model="gemini-embedding-2",
                        contents=text,
                        config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT")
                    )
                    embeddings.append(result.embeddings[0].values)
                    break
                except Exception as e:
                    print(f"Chunk {i} failed (attempt {attempt+1}/3): {e}")
                    time.sleep(2)  # wait before retrying
            else:
                raise RuntimeError(f"Chunk {i} failed after 3 attempts")

            time.sleep(0.3)  # small delay between calls to avoid hammering the API
        return embeddings

    def embed_query(self, text: str) -> list[float]:
        result = client.models.embed_content(
            model="gemini-embedding-2",
            contents=text,
            config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY")
        )
        return result.embeddings[0].values

def save_to_chroma(chunks: list[str]):
    if os.path.exists(CHROMA_PATH):
        shutil.rmtree(CHROMA_PATH)

    db = Chroma.from_texts(
        chunks, GeminiEmbeddings(), persist_directory=CHROMA_PATH
    )
    print(f"Saved {len(chunks)} chunks to {CHROMA_PATH}.")
    return db

chunks = create_chunks(text)
print(len(chunks))

save_to_chroma(chunks)