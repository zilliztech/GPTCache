from gptcache.processor.pre import (
    last_content,
    last_content_with_model,
    all_content,
    nop,
    last_content_without_prompt,
    get_prompt, get_openai_moderation_input,
    concat_all_queries
)

from gptcache.config import Config

def test_last_content():
    content = last_content({"messages": [{"content": "foo1"}, {"content": "foo2"}]})

    assert content == "foo2"



def test_last_content_with_model_separates_models():
    messages = [{"role": "user", "content": "What is the refund policy?"}]
    a = last_content_with_model({"model": "gpt-4o", "messages": messages})
    b = last_content_with_model({"model": "claude-3-5-sonnet", "messages": messages})

    assert a != b
    assert a == last_content_with_model({"model": "gpt-4o", "messages": messages})


def test_last_content_with_model_separates_system_prompts():
    def key(system):
        return last_content_with_model(
            {
                "model": "gpt-4o",
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": "foo"},
                ],
            }
        )

    assert key("Answer briefly.") != key("Answer in detail.")


def test_last_content_with_model_no_separator_collisions():
    # A model name containing the separator text must not collide with a
    # different model/content split.
    a = last_content_with_model(
        {"model": 'x", "content": "y', "messages": [{"role": "user", "content": "z"}]}
    )
    b = last_content_with_model(
        {"model": "x", "messages": [{"role": "user", "content": 'y", "content": "z'}]}
    )

    assert a != b

def test_last_content_without_prompt():
    content = last_content_without_prompt(
        {"messages": [{"content": "foo1"}, {"content": "foo2"}]}
    )
    assert content == "foo2"

    content = last_content_without_prompt(
        {"messages": [{"content": "foo1"}, {"content": "foo2"}]}, prompts=None
    )
    assert content == "foo2"

    content = last_content_without_prompt(
        {"messages": [{"content": "foo1"}, {"content": "foo2"}]}, prompts=["foo"]
    )
    assert content == "2"


def test_all_content():
    content = all_content({"messages": [{"content": "foo1"}, {"content": "foo2"}]})

    assert content == "foo1\nfoo2"


def test_nop():
    content = nop({"str": "hello"})
    assert content == {"str": "hello"}


def test_get_prompt():
    content = get_prompt({"prompt": "foo"})
    assert content == "foo"


def test_get_openai_moderation_input():
    content = get_openai_moderation_input({"input": ["hello", "world"]})
    assert content == "['hello', 'world']"


def test_get_messages_last_content():
    content = last_content({"messages": [{"content": "foo1"}, {"content": "foo2"}]})
    assert content == "foo2"

def test_concat_all_queries():
    config = Config()
    config.context_len = 2
    content = concat_all_queries({"messages":[{"role": "system",   "content": "foo1"}, 
                                        {"role": "user",     "content": "foo2"}, 
                                        {"role": "assistant","content": "foo3"}, 
                                        {"role": "user",     "content": "foo4"}, 
                                        {"role": "assistant","content": "foo5"},
                                        {"role": "user",     "content": "foo6"}]}, **{'cache_config':config})
    assert content == 'USER: foo4\nUSER: foo6'

    
if __name__  == '__main__':   
    test_concat_all_queries()
