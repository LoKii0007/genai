from semantic_router import Route
from semantic_router.routers import SemanticRouter
from semantic_router.encoders import HuggingFaceEncoder


# Route for FAQ-related queries
faq = Route(
    name="faq",
    utterances=[
        "what is your return policy",
        "how do I return an item",
        "can I get a refund",
        "what are the shipping options",
        "how long does delivery take",
        "do you offer free shipping",
        "how can I track my order",
        "what payment methods do you accept",
    ],
)

# Route for chitchat/general conversation
chitchat = Route(
    name="chitchat",
    utterances=[
        "how's the weather today?",
        "how are things going?",
        "lovely weather today",
        "hello",
        "hi there",
        "what's up",
    ],
)


def create_router():
    encoder = HuggingFaceEncoder(
        name="sentence-transformers/all-MiniLM-L6-v2"
    )

    routes = [faq, chitchat]

    router = SemanticRouter(routes=routes, encoder=encoder)

    # Always force-populate the index since auto_sync is broken in this version
    # (missing _write_hash method causes silent failure, and is_ready() can
    # return True even when the index is empty)
    all_utterances = []
    all_route_names = []
    for route in routes:
        for utterance in route.utterances:
            all_utterances.append(utterance)
            all_route_names.append(route.name)

    embeddings = encoder(all_utterances)
    router.index.add(
        embeddings=embeddings,
        routes=all_route_names,
        utterances=all_utterances,
    )

    return router