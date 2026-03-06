import streamlit as st
from faq import get_answer
from router import create_router


@st.cache_resource
def get_router():
    return create_router()


router = get_router()


st.title("E commerce cahtbot")


if "messages" not in st.session_state:
    st.session_state["messages"] = []


def check_route(query):
    route_result = router(query)
    print(route_result)
    route_name = route_result.name
    print(route_name)

    if route_name == "faq":
        return True

    if route_name == "chitchat":
        msg = "That's a fun question, but I'm here to help with e-commerce queries! Try asking about returns, shipping, or payments."
    else:
        msg = "I can't help you with that. Try asking about our products, shipping, or return policies!"

    with st.chat_message("assistant"):
        st.markdown(msg)

    st.session_state.messages.append(
        {"role": "assistant", "content": msg}
    )
    return False


for message in st.session_state["messages"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


query = st.chat_input("enter query")

if query:
    with st.chat_message("user"):
        st.markdown(query)

    st.session_state.messages.append({"role": "user", "content": query})

    if check_route(query):  # Only continue if route is "faq"
        response = get_answer(query)

        with st.chat_message("assistant"):
            st.markdown(response)

        st.session_state.messages.append({"role": "assistant", "content": response})
