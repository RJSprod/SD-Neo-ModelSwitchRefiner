"""Several pictures in one message -- the server's half (docs/07 §70).

2026-12-10: the user asked for several pictures in one message, attached by the
paperclip or picked from the @image list. A message keeps its first picture where it
always has (``Message.image_path``) and the rest in ``Message.more_images``; a send
takes every upload, every picture held and every picture its words name, up to
``MAX_PICTURES``, a video alone; every one goes with the message to the model, is
counted, numbered, listed, drawn and edited with it.

The real conversation service, store and prompt builder, as ``test_plus_conversation``
runs them.
"""

from __future__ import annotations

import logging

import pytest

import mc_llm_attachment_staging as staging
import mc_llm_attachments
import mc_llm_conversation_ops as ops
import mc_llm_conversation_service as service
import mc_llm_media
import mc_llm_vision
import mc_plus
from prompt_master.chat import history as history_module
from prompt_master.chat import prompt as builder
from prompt_master.chat.history import USER, Message
from test_plus_conversation import (Model, chats, current, key_of, plus, png, run, send,  # noqa: F401
                                    snapshot, store, thread)


def staged(colour, name="photo.png"):
    found = staging.stage(png(colour), name)
    assert found.ready, found.reason
    return found.token


def pictures_of(request, at=-1):
    """The picture parts of the ``at``-th message of yours in a request."""
    message = [item for item in request.messages if item["role"] == "user"][at]
    content = message["content"]
    if not isinstance(content, list):
        return []
    return [part for part in content if part.get("type") == "image_url"]


def last_user(conversation):
    return [message for message in current(conversation).messages if message.role == USER][-1]


def refused(conversation, payload, operation_id="op-r"):
    from test_conversation_service import envelope

    outcome = service.submit(envelope("send", current(conversation), payload=payload,
                                      operation_id=operation_id))
    assert outcome["ok"] is False, outcome
    return outcome["error"]


def three(thread):
    """A message of three pictures, sent: ``one.png``, ``two.png``, ``three.png``."""
    tokens = [staged((200, 30, 30), "one.png"), staged((30, 200, 30), "two.png"),
              staged((30, 30, 200), "three.png")]
    send(thread, "these", "op-3", attachment_tokens=tokens)
    return tokens


class TestKept:
    def test_a_message_keeps_its_later_pictures_and_writes_them_only_when_it_has_some(self):
        message = Message(role=USER, versions=["x"], image_path="Ada/a.jpg", image_name="a.png",
                          more_images=[{"path": "Ada/b.jpg", "name": "b.png"}])
        written = message.to_dict()
        assert written["more_images"] == [{"path": "Ada/b.jpg", "name": "b.png"}]
        assert "more_images" not in Message(role=USER, versions=["x"],
                                            image_path="Ada/a.jpg").to_dict()
        back = Message.from_dict(written)
        assert back.more_images == written["more_images"]
        assert back.records == ["Ada/a.jpg", "Ada/b.jpg"] and back.picture_count == 2

    def test_what_is_read_is_bounded_and_needs_a_first_picture(self):
        entries = [{"path": f"Ada/{n}.jpg", "name": f"{n}.png"} for n in range(12)]
        made = {"word": "@image.4", "macro": "krea.cat", "prompt": "a cat"}
        entries[0]["made_from"] = made
        junk = [{"name": "no path"}, "Ada/x.jpg", {"path": "  "}, {"path": 3}]
        back = Message.from_dict({"role": "user", "versions": ["x"], "image_path": "Ada/a.jpg",
                                  "more_images": junk + entries})
        assert len(back.more_images) == history_module.MAX_PICTURES - 1
        assert back.more_images[0] == {"path": "Ada/0.jpg", "name": "0.png", "made_from": made}
        assert Message.from_dict({"role": "user", "versions": ["x"],
                                  "more_images": entries}).more_images == []

    def test_what_is_read_back_for_a_request_is_never_written(self):
        message = Message(role=USER, versions=["x"], image_path="Ada/a.jpg",
                          more_images=[{"path": "Ada/b.jpg", "name": ""}])
        message.more_urls = ["data:image/jpeg;base64,AAAA"]
        assert "more_urls" not in message.to_dict()

    def test_a_branch_carries_them(self, thread, monkeypatch):
        Model(monkeypatch)
        three(thread)
        conversation = current(thread)
        copy = conversation.branch(len(conversation.messages) - 2, "branch-1")
        assert [entry["name"] for entry in copy.messages[-1].more_images] == ["two.png",
                                                                             "three.png"]

    def test_every_count_of_eight_agrees(self):
        assert history_module.MAX_PICTURES == service.MAX_PICTURES == ops.MAX_PICTURES == 8


class TestThePrompt:
    def _message(self):
        message = Message(role=USER, versions=["look"], image_path="Ada/a.jpg",
                          image_name="a.png",
                          more_images=[{"path": "Ada/b.jpg", "name": "b.png"},
                                       {"path": "Ada/c.jpg", "name": "c.png"}])
        message.image = "data:image/jpeg;base64,AAAA"
        message.more_urls = ["data:image/jpeg;base64,BBBB", "data:image/jpeg;base64,CCCC"]
        return message

    def test_every_picture_goes_with_its_message_in_order(self):
        parts = builder._content(self._message(), "look", True)
        assert [part["image_url"]["url"][-4:] for part in parts[:-1]] == ["AAAA", "BBBB", "CCCC"]
        assert parts[-1] == {"type": "text", "text": "look"}

    def test_a_message_not_carried_says_each_picture_was_there(self):
        said = builder._content(self._message(), "look", False)
        assert said == "[image: a.png] [image: b.png] [image: c.png]\nlook"

    def test_each_picture_is_charged(self):
        one = Message(role=USER, versions=["look"], image_path="Ada/a.jpg")
        one.image = "data:image/jpeg;base64,AAAA"
        still = int(builder.IMAGE_TOKENS * builder.CHARS_PER_TOKEN)
        assert builder._cost(self._message(), still=True) - builder._cost(one, still=True) \
            == 2 * still

    def test_the_window_charges_each_picture_a_still(self):
        import mc_llm_window

        class Counter:
            def message(self, text, still=False, media=None):
                return 10 + (0 if not still else builder.IMAGE_TOKENS if media is None
                             else media)

        several = Message(role=USER, versions=["look"], image_path="Ada/a.jpg",
                          more_images=[{"path": "Ada/b.jpg", "name": ""},
                                       {"path": "Ada/c.jpg", "name": ""}])
        one = Message(role=USER, versions=["look"], image_path="Ada/d.jpg")
        found = mc_llm_window.costs([several, one], Counter(), every_picture=True)
        assert found == [10 + 3 * builder.IMAGE_TOKENS, 10 + builder.IMAGE_TOKENS]


class TestSent:
    def test_several_uploads_go_in_one_message_in_order(self, thread, monkeypatch):
        model = Model(monkeypatch)
        tokens = three(thread)
        kept = last_user(thread)
        assert kept.image_name == "one.png"
        assert [entry["name"] for entry in kept.more_images] == ["two.png", "three.png"]
        assert len(pictures_of(model.requests[-1])) == 3
        # Every upload is spent, as one is.
        assert all(staging.resolve(token) is None for token in tokens)

    def test_every_upload_is_numbered_in_the_order_it_came(self, thread, monkeypatch):
        Model(monkeypatch)
        three(thread)
        numbers = mc_plus.state(key_of(thread))["pictures"]
        assert [numbers[record] for record in last_user(thread).records] == [1, 2, 3]
        listed = [item["name"] for item in mc_llm_media.listing(key_of(thread))]
        assert sorted(listed) == ["image.1", "image.2", "image.3"]

    def test_a_thread_written_before_its_numbers_numbers_every_picture(self, chats):
        found = chats.new("Ada")
        found.append(USER, "these", image_path="Ada/a.jpg",
                     more_images=[{"path": "Ada/b.jpg", "name": ""}])
        found.append(USER, "and this", image_path="Ada/c.jpg")
        chats.save(found)
        key = key_of(found)
        mc_llm_media.number_history(key, current(found).messages)
        numbers = mc_plus.state(key)["pictures"]
        assert [numbers.get(record) for record in ("Ada/a.jpg", "Ada/b.jpg", "Ada/c.jpg")] \
            == [1, 2, 3]

    def test_the_same_upload_or_hold_given_twice_goes_once(self, thread, monkeypatch):
        Model(monkeypatch)
        three(thread)
        token = staged((9, 9, 9), "new.png")
        send(thread, "this", "op-4", attachment_token=token, attachment_tokens=[token])
        assert last_user(thread).more_images == []
        send(thread, "that", "op-5", media=[{"kind": "image", "number": 2},
                                            {"kind": "image", "number": 2}])
        assert last_user(thread).image_name == "@image.2"
        assert last_user(thread).more_images == []

    def test_two_held_pictures_go_together(self, thread, monkeypatch):
        model = Model(monkeypatch)
        three(thread)
        send(thread, "again", "op-4", media=[{"kind": "image", "number": 3},
                                             {"kind": "image", "number": 1}])
        kept = last_user(thread)
        assert kept.image_name == "@image.3"
        assert [entry["name"] for entry in kept.more_images] == ["@image.1"]
        assert len(pictures_of(model.requests[-1])) == 2

    def test_the_pictures_a_message_names_all_go(self, thread, monkeypatch):
        model = Model(monkeypatch)
        mc_plus.set_state(key_of(thread), on=True)  # @image.N is Conversation+'s (2026-12-15)
        three(thread)
        send(thread, "compare @image.2 with @image.3", "op-4")
        kept = last_user(thread)
        assert [kept.image_name] + [entry["name"] for entry in kept.more_images] == [
            "@image.2", "@image.3"]
        assert len(pictures_of(model.requests[-1])) == 2

    def test_the_ones_it_names_go_after_its_own(self, thread, monkeypatch):
        Model(monkeypatch)
        mc_plus.set_state(key_of(thread), on=True)  # @image.N is Conversation+'s (2026-12-15)
        three(thread)
        send(thread, "and @image.1", "op-4", attachment_token=staged((9, 9, 9), "new.png"))
        kept = last_user(thread)
        assert kept.image_name == "new.png"
        assert [entry["name"] for entry in kept.more_images] == ["@image.1"]

    def test_in_a_plain_thread_a_picture_named_is_a_word(self, thread, monkeypatch):
        """2026-12-15: "I actually don't want any of these tools to be available to the
        normal conversation mode": @image.N attaches only in a Conversation+ thread."""
        model = Model(monkeypatch)
        three(thread)
        send(thread, "compare @image.2 with @image.3", "op-4")
        kept = last_user(thread)
        assert kept.image_path == "" and kept.more_images == []
        assert pictures_of(model.requests[-1]) == []

    def test_one_held_and_named_goes_once(self, thread, monkeypatch):
        Model(monkeypatch)
        three(thread)
        send(thread, "@image.1 and @image.1 again", "op-4",
             media={"kind": "image", "number": 1})
        kept = last_user(thread)
        assert kept.image_name == "@image.1" and kept.more_images == []

    def test_more_than_eight_is_refused(self, thread, monkeypatch):
        Model(monkeypatch)
        tokens = [staged((n, n, n), f"{n}.png") for n in range(9)]
        found = refused(thread, {"text": "all", "attachment_tokens": tokens})
        assert found["code"] == service.INVALID_INPUT
        assert found["message"] == "A message carries at most 8 pictures."
        found = refused(thread, {"text": "all", "media": [{"kind": "image", "number": n}
                                                          for n in range(1, 10)]})
        assert found["message"] == "A message carries at most 8 pictures."

    def test_eight_and_one_more_named_is_refused_and_nothing_is_kept(self, thread, monkeypatch):
        Model(monkeypatch)
        mc_plus.set_state(key_of(thread), on=True)  # @image.N is Conversation+'s (2026-12-15)
        three(thread)
        before = len(current(thread).messages)
        tokens = [staged((n, n, n), f"{n}.png") for n in range(8)]
        found = refused(thread, {"text": "and @image.1", "attachment_tokens": tokens})
        assert found["message"] == "A message carries at most 8 pictures."
        assert len(current(thread).messages) == before

    def test_nine_are_refused_before_any_is_looked_for(self, thread, monkeypatch):
        Model(monkeypatch)
        tokens = [staged((n, n, n), f"{n}.png") for n in range(8)] + ["NotStagedAtAll"]
        assert refused(thread, {"text": "all", "attachment_tokens": tokens})["message"] \
            == "A message carries at most 8 pictures."

    def test_one_held_beyond_eight_is_let_go_of(self, thread, monkeypatch):
        Model(monkeypatch)
        three(thread)
        let_go = []
        monkeypatch.setattr(ops, "_let_go", lambda found: let_go.append(found))
        tokens = [staged((n, n, n), f"{n}.png") for n in range(8)]
        refused(thread, {"text": "all", "attachment_tokens": tokens,
                         "media": {"kind": "image", "number": 1}})
        assert [(found.kind, found.number) for found in let_go] == [("image", 1)]

    @pytest.mark.parametrize("payload, said", [
        ({"attachment_tokens": "not a list"}, "attachment_tokens must be a list."),
        ({"attachment_tokens": ["fine", "not valid!"]},
         "attachment_tokens is not a valid identifier."),
        ({"media": [{"kind": "image", "number": 1}, {"kind": "audio", "number": 1}]},
         "That picture or video cannot be attached."),
    ])
    def test_a_bad_entry_in_a_list_is_refused(self, thread, monkeypatch, payload, said):
        Model(monkeypatch)
        found = refused(thread, dict({"text": "this"}, **payload))
        assert found["code"] == service.INVALID_INPUT and found["message"] == said

    def test_the_log_counts_pictures_and_never_names_them(self, thread, monkeypatch, caplog):
        Model(monkeypatch)
        with caplog.at_level(logging.INFO, logger="model_chain"):
            three(thread)
        said = "\n".join(record.getMessage() for record in caplog.records)
        assert "a message is sent with 3 pictures" in said
        assert "3 of the thread's 3 pictures sent (the last one)" in said
        assert "one.png" not in said and "two.png" not in said

    def test_under_the_last_one_only_the_newest_messages_pictures_go(self, thread, monkeypatch):
        model = Model(monkeypatch)
        three(thread)
        send(thread, "and this", "op-4", attachment_token=staged((9, 9, 9), "new.png"))
        assert len(pictures_of(model.requests[-1])) == 1
        assert pictures_of(model.requests[-1], at=-2) == []

    def test_under_every_one_each_message_goes_with_all_of_its_own(self, thread, monkeypatch):
        model = Model(monkeypatch)
        monkeypatch.setattr(mc_llm_vision, "every_picture", lambda: True)
        three(thread)
        send(thread, "and this", "op-4", attachment_token=staged((9, 9, 9), "new.png"))
        assert len(pictures_of(model.requests[-1])) == 1
        assert len(pictures_of(model.requests[-1], at=-2)) == 3

    def test_a_later_picture_whose_file_is_gone_is_left_out(self, thread, monkeypatch):
        model = Model(monkeypatch)
        three(thread)
        gone = mc_llm_attachments.locate(last_user(thread).more_images[0]["path"])
        gone.unlink()
        mc_llm_attachments._fitted.clear()
        run("regenerate", current(thread), index=len(current(thread).messages) - 1,
            operation_id="op-4")
        assert len(pictures_of(model.requests[-1])) == 2


class TestNamedAndAlone:
    """What a message's words attach (``ops._named_all``) and the one rule a video
    keeps (``ops._one_video_alone``), against stand-ins of the media module."""

    class Found:
        def __init__(self, kind, number):
            self.kind, self.number = kind, number
            self.video = kind == "video"

    def _names(self, monkeypatch, *names, missing=()):
        resolved, let_go = [], []
        monkeypatch.setattr(mc_llm_media, "references",
                            lambda text: [{"kind": kind, "number": number, "again": False,
                                           "word": f"@{kind}.{number}"}
                                          for kind, number in names])

        def resolve(key, reference, how):
            if reference["number"] in missing:
                raise service.Refused(service.INVALID_INPUT, "There is no such picture.")
            found = self.Found(reference["kind"], reference["number"])
            resolved.append(found)
            return found

        monkeypatch.setattr(ops, "_resolved_media", resolve)
        monkeypatch.setattr(ops, "_let_go", lambda found: let_go.append(found))
        return resolved, let_go

    def test_a_first_named_video_goes_alone_with_nothing_of_its_own(self, monkeypatch):
        self._names(monkeypatch, ("video", 1), ("image", 2))
        found = ops._named_all(None, "text", False, [])
        assert [(each.kind, each.number) for each in found] == [("video", 1)]

    def test_after_anything_of_its_own_a_named_video_is_words_alone(self, monkeypatch):
        self._names(monkeypatch, ("video", 1), ("image", 2), ("image", 2), ("image", 3))
        found = ops._named_all(None, "text", True, [self.Found("image", 3)])
        assert [(each.kind, each.number) for each in found] == [("image", 2)]

    def test_a_name_refused_lets_go_of_the_ones_before_it(self, monkeypatch):
        resolved, let_go = self._names(monkeypatch, ("image", 1), ("image", 2), missing=(2,))
        with pytest.raises(service.Refused):
            ops._named_all(None, "text", False, [])
        assert let_go == resolved and len(resolved) == 1

    def test_a_video_goes_alone(self):
        class Upload:
            def __init__(self, video=None):
                self.video = video

        ops._one_video_alone([Upload(video=object())], [])
        ops._one_video_alone([], [self.Found("video", 1)])
        ops._one_video_alone([Upload(), Upload()], [self.Found("image", 1)])
        for uploads, found in (([Upload(video=object()), Upload()], []),
                               ([Upload()], [self.Found("video", 1)]),
                               ([], [self.Found("video", 1), self.Found("image", 2)])):
            with pytest.raises(service.Refused) as refusal:
                ops._one_video_alone(uploads, found)
            assert refusal.value.message == ("A video goes alone in its message: send the "
                                             "pictures in another one.")


class TestShown:
    def test_the_snapshot_draws_every_picture(self, thread, monkeypatch):
        Model(monkeypatch)
        three(thread)
        message = [row for row in snapshot(thread)["messages"]
                   if row["role"] == "user"][-1]
        attachment = message["attachment"]
        assert attachment["name"] == "one.png" and attachment["url"]
        assert [(more["name"], more["available"], bool(more["url"]))
                for more in attachment["more"]] == [("two.png", True, True),
                                                    ("three.png", True, True)]

    def test_a_message_of_one_picture_has_no_more(self, thread, monkeypatch):
        Model(monkeypatch)
        send(thread, "one", "op-1", attachment_token=staged((1, 2, 3)))
        message = [row for row in snapshot(thread)["messages"]
                   if row["role"] == "user"][-1]
        assert "more" not in message["attachment"]

    def test_a_later_picture_a_macro_made_says_so(self, plus, monkeypatch):
        from test_plus_attach import PROMPT, made_picture

        Model(monkeypatch)
        _, number = made_picture(plus)
        send(plus, "both", "op-1", attachment_token=staged((1, 2, 3)),
             media={"kind": "image", "number": number})
        message = [row for row in snapshot(plus)["messages"]
                   if row["role"] == "user"][-1]
        assert message["attachment"]["more"][0]["made"]["prompt"] == PROMPT
        assert "made" not in message

    def test_conversation_plus_numbers_every_picture_to_the_page_and_the_model(
            self, plus, monkeypatch):
        model = Model(monkeypatch)
        three(plus)
        message = [row for row in snapshot(plus)["messages"]
                   if row["role"] == "user"][-1]
        assert message["plus_picture"] == 1 and message["plus_more"] == [2, 3]
        assert model.last_user().startswith(
            "[picture 1: @image.1] [picture 2: @image.2] [picture 3: @image.3] these")

    def test_each_made_picture_brings_its_line_after_the_numbers(self, plus, monkeypatch):
        from test_plus_attach import PROMPT, made_picture

        model = Model(monkeypatch)
        _, first = made_picture(plus, prompt="the first")
        _, second = made_picture(plus, prompt=PROMPT, colour=(9, 9, 9))
        send(plus, "both", "op-1", media=[{"kind": "image", "number": first},
                                          {"kind": "image", "number": second}])
        said = model.last_user()
        assert said.startswith(f"[picture 1: @image.{first}] [picture 2: @image.{second}] "
                               f"[@image.{first} was made")
        assert "from this prompt: the first]" in said and f"from this prompt: {PROMPT}]" in said
        assert said.index("the first]") < said.index(PROMPT)

    def test_llm_studio_draws_them_side_by_side(self, thread, monkeypatch):
        import mc_llm_chat_panel as panel

        Model(monkeypatch)
        three(thread)
        body = panel._body(last_user(thread))
        assert body.startswith('<div class="mc-llm-attached-many"><img ')
        assert body.count('class="mc-llm-attached"') == 3 and body.endswith("these")


class TestEdited:
    def _edit(self, thread, payload):
        conversation = current(thread)
        index = len(conversation.messages) - 2
        run("edit_message", conversation, index=index, operation_id="op-e",
            payload=dict({"text": "edited"}, **payload))
        return current(thread).messages[index]

    def test_keeping_keeps_them_all(self, thread, monkeypatch):
        Model(monkeypatch)
        three(thread)
        edited = self._edit(thread, {"image_action": "keep"})
        assert edited.text == "edited" and len(edited.more_images) == 2

    def test_removing_the_picture_removes_them_all(self, thread, monkeypatch):
        Model(monkeypatch)
        three(thread)
        edited = self._edit(thread, {"image_action": "remove"})
        assert edited.image_path == "" and edited.more_images == []

    def test_one_put_in_their_place_is_the_messages_only_one(self, thread, monkeypatch):
        Model(monkeypatch)
        three(thread)
        edited = self._edit(thread, {"image_action": "replace",
                                     "attachment_token": staged((5, 5, 5), "new.png")})
        assert edited.image_name == "new.png" and edited.more_images == []

    def test_llm_studios_edit_keeps_them_while_its_chip_shows_the_first(self, thread,
                                                                        monkeypatch):
        import mc_llm_chat_panel as panel
        from PIL import Image

        Model(monkeypatch)
        three(thread)
        conversation = current(thread)
        index = len(conversation.messages) - 2
        with Image.open(mc_llm_attachments.locate(conversation.messages[index].image_path)) as kept:
            chip = kept.copy()
        panel._commit_edit("Ada", thread.identifier, index, "edited", chip)
        edited = current(thread).messages[index]
        assert edited.text == "edited" and len(edited.more_images) == 2

    def test_llm_studios_edit_with_another_picture_leaves_that_one(self, thread, monkeypatch):
        import mc_llm_chat_panel as panel
        from PIL import Image

        Model(monkeypatch)
        three(thread)
        index = len(current(thread).messages) - 2
        # Another picture the kept one's size, so only its pixels tell them apart.
        with Image.open(mc_llm_attachments.locate(current(thread).messages[index].image_path)) \
                as kept:
            size = kept.size
        panel._commit_edit("Ada", thread.identifier, index, "edited",
                           Image.new("RGB", size, (7, 7, 7)))
        assert current(thread).messages[index].more_images == []
