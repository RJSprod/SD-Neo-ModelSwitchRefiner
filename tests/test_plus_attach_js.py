"""What a hold attaches goes by its number (docs/28 §21).

2026-12-10: "long press, or right click an image or video should attach it to my
reply". A picture or video of the thread's, attached by a hold on it, is the draft's
attachment as one from the paperclip is, but by its number (``ref``): the store sends
it as ``media``, never as an uploaded picture's token, and the chip's copy of it is
its own, so taking it off never lets go of an address the card still shows.
"""

from __future__ import annotations

from test_assistant_js import run

SEND = """
const store = new NS.Store();
store.serverEpoch = "e";
store.selection = {character: "Ada", thread: "t1", epoch: "x"};
const sent = [];
store.send = (envelope) => { sent.push(JSON.parse(JSON.stringify(envelope))); return Promise.resolve({ok: true}); };
"""


class TestTheStoreSendsItByItsNumber:
    def test_a_held_picture_goes_as_media_and_never_as_a_token(self):
        found = run(SEND + """
            store.setDraftText("make it night");
            store.setAttachment({localId: "a1", state: "ready", ref: {kind: "image", number: 3},
                                 name: "@image.3", preview: "data:image/jpeg;base64,AA"});
            store.submit().then(() => {
                const payload = sent[0].payload;
                console.log(JSON.stringify({text: payload.text, media: payload.media,
                                            token: "attachment_token" in payload,
                                            after: store.draft().attachment}));
            });
        """, sources=("store",))

        assert found == {"text": "make it night", "media": {"kind": "image", "number": 3},
                         "token": False, "after": None}

    def test_a_video_goes_as_a_video(self):
        found = run(SEND + """
            store.setAttachment({localId: "a1", state: "ready", ref: {kind: "video", number: "2"},
                                 kind: "video", name: "@video.2"});
            store.submit().then(() => console.log(JSON.stringify(sent[0].payload.media)));
        """, sources=("store",))

        assert found == {"kind": "video", "number": 2}

    def test_an_uploaded_picture_still_goes_by_its_token(self):
        found = run(SEND + """
            store.setAttachment({localId: "a1", state: "ready", token: "tok-1", name: "photo.png"});
            store.submit().then(() => {
                const payload = sent[0].payload;
                console.log(JSON.stringify({token: payload.attachment_token, media: "media" in payload}));
            });
        """, sources=("store",))

        assert found == {"token": "tok-1", "media": False}

    def test_one_not_ready_goes_by_neither(self):
        found = run(SEND + """
            store.setDraftText("words");
            store.setAttachment({localId: "a1", state: "failed", ref: {kind: "image", number: 3}});
            store.submit().then(() => console.log(JSON.stringify(Object.keys(sent[0].payload).sort())));
        """, sources=("store",))

        assert found == ["text"]


class TestItsCopyIsItsOwn:
    def test_taking_it_off_lets_go_of_no_address(self):
        found = run("""
            const revoked = [];
            URL.revokeObjectURL = (address) => revoked.push(address);
            const store = new NS.Store();
            store.selection = {character: "Ada", thread: "t1", epoch: "x"};
            store.setAttachment({localId: "a1", state: "ready", ref: {kind: "image", number: 1},
                                 preview: "blob:shown-on-the-card"});
            store.setAttachment(null);
            store.setAttachment({localId: "a2", state: "ready", token: "t", preview: "blob:uploaded"});
            store.setAttachment(null);
            console.log(JSON.stringify(revoked));
        """, sources=("store",))

        # An uploaded picture's preview is the draft's own, and goes with it.
        assert found == ["blob:uploaded"]
