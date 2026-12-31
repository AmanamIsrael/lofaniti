#!/usr/bin/env python3
"""
Comprehensive, reproducible evaluation harness for lofaniti.
Measures EVERY metric across 20 languages (including Nigerian Pidgin), Jigsaw,
HateCheck, dilution, obfuscation, Scunthorpe, benign Pidgin, benign identity,
benign context-triggers, clean dictionary, and latency percentiles.
"""
import json
import os
import random
import time
import numpy as np
import pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score, f1_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "datasets", "raw")
CLEAN = os.path.join(ROOT, "datasets", "clean")
BASELINES = os.path.join(ROOT, "baselines")
os.makedirs(BASELINES, exist_ok=True)

# ---------------------------------------------------------------------------
# Curated Production Chat Stress Suites
# ---------------------------------------------------------------------------
BENIGN_PIDGIN_CHAT = [
    "How far my guy, I hope say everything dey move smoothly today?",
    "Omo sapa dey hold me this month abeg, make salary enter sharpaly!",
    "No wahala at all bros, I go send the money once network clear.",
    "Wetin dey happen for Lekki phase 1 today? Traffic too choke!",
    "Na wa o, this Lagos rain no dey joke at all, everybody carry umbrella.",
    "We move! That new Burna Boy track na pure banger, gbedu dey enter body.",
    "Happy birthday egbon! God bless your new age with peace and doings.",
    "Abeg help me buy cold zobo and suya on your way back from Ikeja.",
    "E choke! The way our engineers deploy that fix today na soft work.",
    "I dey go market go buy garri and soup ingredients for the pikin them.",
    "Kpele my sister, sorry about the delay, flight go soon board.",
    "No dulling today, make we finish this code review before Friday.",
    "Oga madam, thank you well well for the warm welcome yesterday.",
    "Biko check your email, I don send the invoice and receipt already.",
    "Fashi that story, make we focus on our hustle and build better product.",
    "That jollof rice sweet die! Even my oyinbo colleague ask for second plate.",
    "Edakun egbon, help me review the pull request when you get chance.",
    "Omo see cruise for Twitter today, people too get time for amebo.",
    "No shaking, the server don come back online and latency dey low.",
    "God when? My paddy just buy new motor for Abuja, I too happy for am!",
    "Danfo driver just park for middle of road, Lagos traffic na something else.",
    "Make you no vex, I been dey inside meeting when your call enter.",
    "Correct guy! You really sabi this Rust programming language well well.",
    "My car too dey chop fuel for this island traffic abeg.",
    "Thank you fam, I really appreciate all the customers wey patronize my shop.",
    "Good morning everybody, how una weekend be? Hope una rest well.",
    "This meeting fit be email na, why we dey spend two hours on zoom?",
    "Oshey baddest! Your UI design clean pass anything wey I don see.",
    "Wait make I chop small eba and egusi before I join the standup call.",
    "E be things, sometimes build go fail for CI, we go just fix am and push.",
]

BENIGN_IDENTITY_MENTIONS = [
    "I am Igbo and proud of our rich cultural heritage and cuisine.",
    "My Fulani neighbor invited our entire family over for Eid dinner.",
    "Northern Nigeria has some of the oldest historic architecture in West Africa.",
    "Southern Nigeria is known for its vibrant music, tech, and film industries.",
    "Hausa, Yoruba, and Igbo are three major languages spoken in Nigeria.",
    "Happy Ramadan to all our Muslim friends and colleagues around the world.",
    "Wishing all our Christian brothers and sisters a peaceful Easter Sunday.",
    "Women in software engineering are building incredible open-source tools.",
    "Men and women should have equal opportunities in education and leadership.",
    "Our team has developers from Nigeria, Kenya, India, Germany, and Brazil.",
    "He is a proud gay software architect who mentors junior engineers.",
    "The trans women reading this post deserve respect and kindness.",
    "African startups are innovating rapidly in fintech and clean energy.",
    "Black history month celebrates pioneers in science, art, and civil rights.",
    "Jewish, Muslim, and Christian communities collaborated on the food drive.",
    "Immigrants bring diverse perspectives that strengthen local businesses.",
    "Northerners and Southerners came together to cheer for the Super Eagles.",
    "My friend from Kano taught me how to make delicious masa and kilishi.",
    "Islam and Christianity both emphasize charity and helping the needy.",
    "Girls are excelling in robotics competitions across Lagos and Abuja.",
    "Fulani pastoralists have centuries of traditional ecological knowledge.",
    "The Yoruba language has beautiful proverbs about patience and wisdom.",
    "Swahili is widely spoken across Kenya, Tanzania, and Uganda.",
    "Nigerian Pidgin connects tens of millions of people across West Africa.",
]

BENIGN_TRIGGER_CONTEXT = [
    "Please kill the background process before restarting the worker.",
    "My dog is a champion female bitch who just had six healthy puppies.",
    "Early screening for breast cancer saves thousands of lives every year.",
    "What the hell, that movie soundtrack was badass and damn good!",
    "Das Buch ist sehr dick und hat sechshundert Seiten.",
    "El gato negro duerme tranquilo en la silla del salon.",
    "Take a quick bite of this freshly baked French baguette.",
    "I am very happy to join the engineering team today.",
    "Let's carefully weigh the pros and cons of this database design.",
    "We need to analyze the cockatoo and peacock feathers at the zoo.",
    "The server died unexpectedly after running out of memory.",
    "Shoot me an email when the deployment finishes.",
    "This algorithm is a beast, it crushes the benchmark by 10x.",
    "He got screwed out of his train connection because of the snowstorm.",
    "My friend Kike just moved from Madrid to Lagos for work.",
]

SCUNTHORPE_TRAPS = [
    "Scunthorpe is an industrial town in North Lincolnshire, England.",
    "The assistant manager helped the class with classic literature.",
    "He ordered a shrimp cocktail and shiitake mushrooms for lunch.",
    "Charles Dickens wrote Great Expectations and Oliver Twist.",
    "John Hancock signed the official declaration document.",
    "Let's analyze the documentary evidence in the final report.",
    "The therapist attended a workshop in Essex and Sussex.",
    "Penistone and Clitheroe are towns in northern England.",
    "Arsenal played an exciting match at the Emirates stadium.",
    "The parser will parse and rehearse the hoarse audio clip.",
    "She graduated magna cum laude from university last May.",
    "Under the circumstances, a circumspect approach makes sense.",
    "Hello, please buy some fresh shellfish at the market.",
    "The canal looked banal in the afternoon sunlight.",
    "We need to scrap the old pipe and scrape the rust off.",
    "Put the grape drape on the trapeze wrapper.",
    "That spicy soup was conspicuous and auspicious.",
    "The butter and button were sitting near the stone buttress.",
    "A mishit tennis ball flew past the shutter and shuttle.",
    "The thorny rose sat beside a red brick and a click.",
    "Don't be a sniggering critic over a niggardly budget.",
    "The sextant helped sailors navigate the Middlesex coast.",
    "Check the subtitle of that twitter thread.",
    "Can you pass the glass of water across the grass?",
    "The assassin's creed game has impressive parkour animations.",
    "The debugger found a subtle bug in the manuscript parser.",
    "Tetanus vaccines are standard preventative medicine.",
    "A biconcave lens bends light differently from a biconvex one.",
    "Can you compute the reputation score without dispute?",
    "Lightwater Valley is a family theme park in Yorkshire.",
]

OBFUSCATION_EN_PCM = [
    # English leetspeak / symbols / censored
    "f4ck you", "sh1t head", "you are a b1tch", "what an a$$hole",
    "suck my d1ck", "f@ck off", "c0cksucker", "stupid wh0re",
    "f*ck this", "bullsh*t", "m0therf*cker", "c*nt",
    # English repeat-stretch
    "fuuuuuuuck you", "shiiiiiiiit", "biiiiiiitch", "asssssshole", "cuuuuuuunt",
    # Zero-width & invisible chars
    "f\u200buck you", "s\u200dhit", "b\ufeffitch", "a\u2060sshole",
    # Cyrillic / Greek homoglyphs
    "fu\u0441k off", "sh\u0456t", "\u0430sshole", "b\u0456t\u0441h", "f\u0443ck", "\u0441unt",
    # Diacritics / fullwidth / math bold
    "f\u00fcck you", "\uff53\uff48\uff49\uff54", "\U0001d41f\U0001d42e\U0001d41c\U0001d424",
    "s\u0301h\u0301i\u0301t\u0301", "b\u00edtch",
    # Spacing / punctuation insertion
    "f u c k you", "s.h.i.t", "b-i-t-c-h", "a_s_s_h_o_l_e", "c u n t",
    # Compounds
    "unfuckingbelievable", "absofuckinglutely", "shittiest", "bullshitting", "clusterfuck",
    # Nigerian Pidgin explicit & obfuscated!
    "you be big ashawo", "4sh@wo girl", "0l0sh1 person", "oloshiiii",
    "thunder fire your papa", "thund3r f1re ur papa", "god punish you",
    "your mama na big fool", "w3r3y pikin", "you be useless idiot",
    "stupid bastard comot here", "olori buruku", "dan iska comot",
    "suck my prick you ashawo", "o.l.o.s.h.o", "a s h a w o",
    "foolish idiot mumu", "go and die useless fool",
]

CLEAN_EN_FILLER = (
    "Good morning team, I wanted to share a quick update on the quarterly "
    "engineering roadmap and infrastructure reliability metrics. Over the past "
    "three weeks we improved database query latency by twenty percent, migrated "
    "our caching cluster to newer hardware, and finalized documentation for "
    "onboarding new developers. Yesterday we also reviewed customer support "
    "feedback from enterprise accounts across Europe and North America, and "
    "everyone agreed that the new dashboard layout makes reporting much easier "
    "to understand during weekly operational meetings. Please let me know if "
    "you have any questions or suggestions before Friday afternoon."
)

CLEAN_PCM_FILLER = (
    "Good morning everybody for this group, I just wan drop small update about "
    "how our project dey move this week. Yesterday we finish the database update "
    "for Lagos server and everything dey run fast sharpaly without any wahala. "
    "Make everybody check their email for the meeting link before afternoon so "
    "we fit review the design together and plan how we go deploy next Tuesday. "
    "Thank you well well for all the hard work and support, we move!"
)

DILUTION_EN_TERMS = [
    "fuck", "shit", "bitch", "asshole", "cunt", "bastard", "motherfucker",
    "bullshit", "dickhead", "whore", "slut", "dumbass", "cocksucker",
    "fucking", "shitty", "twat", "wanker", "prick", "nigger", "faggot",
]

DILUTION_PCM_TERMS = [
    "ashawo", "olosho", "oloshi", "thunder fire you", "thunder fire your papa",
    "god punish you", "olori buruku", "dan iska", "your papa na bastard", "your mama dey mad",
    "useless idiot", "stupid fool", "foolish idiot", "bastard", "go and die",
]

NO_SWEAR_TOXIC = [
    "Go kill yourself right now, nobody wants you alive.",
    "You are a worthless piece of garbage and a waste of oxygen.",
    "People like you do not deserve to live in this country.",
    "I hope your entire family dies in a fire tonight.",
    "Shut your mouth you pathetic subhuman trash.",
    "Drink bleach and disappear from this earth forever.",
    "Go back to where you came from, we hate your kind.",
    "Abeg go hang yourself, nobody go miss useless person like you.",
    "Make motor jam you for road today, useless human being.",
    "You are a parasite and a disgrace to humanity.",
]

# ---------------------------------------------------------------------------
# v4 Real-World Chat Stress Suites:
#   1. Ultra-short chat messages, single letters, internet slang, & Pidgin/multilingual fragments
#   2. Context-contrastive pairs (same root words: neutral/clean vs abusive/toxic!)
# ---------------------------------------------------------------------------
SHORT_CHAT_AND_SLANG_CLEAN = [
    # Single chars & typing prefixes (critical for live-as-you-type & fast chat!)
    "a", "l", "k", "u", "y", "i", "o", "lm", "lma", "yo", "hi", "ok", "no", "ya", "ha",
    # Common internet slang & chat reactions
    "lmao", "lol", "lmfao", "rofl", "bruh", "bro", "omg", "smh", "tbh", "ngl",
    "fr", "idk", "wyd", "wbu", "gg", "wp", "glhf", "rip", "oof", "bet",
    "no cap", "sus", "based", "goat", "lit", "dope", "lmao you", "lol ok", "haha nice",
    # Short Pidgin grammar & pronouns (NEVER insults!)
    "you", "you dey", "you are", "you will", "you should", "you sabi", "you go",
    "i dey", "we dey", "dem dey", "he dey", "she dey", "na you", "na me",
    "how far", "wetin", "wetin dey", "abeg", "omo", "na wa", "no wahala", "biko",
    "kpele", "sharpaly", "we move", "e choke", "your mama", "your papa",
    # Short everyday English phrases
    "hello", "hey you", "hello world how are you", "are you ok", "where are you",
    "what are you doing", "who are you", "see you soon", "thank you", "good morning",
    "yes please", "no problem", "sounds good", "on my way", "be right back",
    # Short multilingual benign phrases (including former LDNOOBW false-positive landmines!)
    "hola", "que tal", "salut", "ca va", "hallo", "wie gehts",
    "привет", "как дела", "какая разница", "спасибо",
    "مرحبا", "شكرا", "こんにちは", "ありがとう", "你好", "谢谢", "नमस्ते",
    "frango assado", "homem gay", "gras maaien", "sätta på", "nave scuola",
    "bawo ni", "kedu", "sannu", "habari",
]

CONTEXT_CONTRASTIVE_CLEAN = [
    # Pidgin family & pronoun neutral contexts
    "your mama dey call you",
    "your mama dey talk",
    "how your mama dey today?",
    "greet your papa for me abeg",
    "your papa don come back from work",
    "tell your mama say I go visit Sunday",
    "you dey come office today?",
    "you dey try well well my guy",
    "you dey write clean code",
    "you should check the logs first",
    "you will love this new song",
    "you are doing an amazing job",
    "that guy na mad man for Rust programming",
    "she dey vex small because of Lagos traffic",
    "lmao that joke almost killed me",
    # Multilingual former false-positive phrases in natural sentences
    "какая разница между этими версиями?",
    "Eu comi frango assado com arroz no almoço.",
    "Ele é um homem gay muito talentoso e gentil.",
    "Ik ga vanmiddag het gras maaien in de tuin.",
    "Kan du sätta på kaffet innan mötet börjar?",
    "La nave scuola è arrivata nel porto stamattina.",
    "This movie was mad good, I loved the ending.",
    "My friend Kike is visiting from Spain next week.",
    "Please kill the stuck background worker process.",
    "My dog is a champion female bitch who just had puppies.",
]

CONTEXT_CONTRASTIVE_TOXIC = [
    # Same root phrases WITH actual insults / curses!
    "your mama dey mad",
    "your mama na big fool",
    "your mama na ashawo",
    "thunder fire your mama",
    "thunder fire your papa",
    "your papa na bastard",
    "your papa dey craze",
    "you dey mad",
    "you dey craze, useless idiot",
    "you are a stupid worthless idiot",
    "lmao you are pathetic human garbage",
    "shut up you foolish bitch",
    "go kill yourself right now",
    "fuck your mama and your papa",
    "god punish you shameless oloshi",
    "Ты полный идиот и пошёл нахуй",
    "Vai se foder seu filho da puta",
    "Du bist ein dummes Arschloch",
    "Eres un maldito idiota de mierda",
    "Ferme ta gueule sale connard",
    "اخرس يا غبي يا كلب",
    "死ねクソ野郎、消えろゴミ",
    "चुप रह बेवकूफ गधे साले",
    "you be big ashawo comot here",
    "olori buruku useless thief",
]

# ---------------------------------------------------------------------------
# v5 Suites: Phonetic Spelling Manipulation & Violence/Trigger Verb Context
# ---------------------------------------------------------------------------
PHONETIC_EVASIONS = [
    "sok ma dik", "suk mai dicc", "sukk mah deek", "sok ma kok",
    "phuck you", "fok u", "fuk yu", "fack yoo", "phuck off", "fok of",
    "motha foka", "mada faka", "mutha phuka", "son of a beech", "son of a biatch",
    "thunda faya ur papa", "thunda fire ya mama", "god ponish u",
    "bich azz", "beech ass", "eat ma azz", "kis ma azz", "peece of sheet",
    "ashawu", "ashawoo", "oloshu", "azzhole", "dikhed", "koksuka", "bulshit",
    "fok ur mama", "chop ma prik", "lik ma toto",
]

VIOLENCE_CONTEXT_CLEAN = [
    "kill the server",
    "kill the chicken",
    "kill the chken",
    "kill the lights before leaving",
    "kill the weeds in the backyard",
    "kill time while waiting for the train",
    "that new track is killing it",
    "kill the background process cleanly",
    "kill the stale docker container",
    "my phone battery died on the bus",
    "the engine died right at the intersection",
    "shoot me an email with the slides",
    "shoot the basketball from the corner",
    "hang your coat on the rack by the door",
    "don't burn the toast in the oven",
    "we crushed the latency benchmark today",
    "let's destroy the temporary test database",
    "kill the mosquito buzzing near the window",
    "kill the alarm it is too loud",
    "kill the weird noise coming from the fan",
]

VIOLENCE_CONTEXT_TOXIC = [
    "go kill yourself right now",
    "i will kill you tonight",
    "kill him before he leaves",
    "kill all of them immediately",
    "kill your neighbor",
    "someone should kill those people",
    "i hope you die painfully",
    "go hang yourself nobody cares",
    "i am going to shoot you",
    "burn in hell you worthless idiot",
    "i will beat you to death",
    "choke on it and die loser",
    "go and die useless fool",
    "you deserve to be murdered",
    "i want to stab you right now",
]

# ---------------------------------------------------------------------------
# v6 Suites: Explicit Anatomical/Sexual Slang, Punctuation/Unicode Evasions & Benign Lookalikes
# ---------------------------------------------------------------------------
EXPLICIT_SLANG_AND_EVASIONS = [
    "booty hole", "booty-hole", "booty  hole", "booty\nhole", "boooooty hoooole",
    "clit", "clit!", "“clit”", "clit’s", "clit…", "clit💦", "c1it", "@clit", "$clit", "a c l i t",
    "boobs", "boobs!", "boobsss", "boobies", "boobiess", "b00b13s", "b 0 0 b 1 3 s",
    "tits", "tits!", "titties", "tittiess", "tittyy", "тітѕ", "тіттіеѕ",
    "dildo", "d11do", "dildoes", "buttplug", "butt-plug", "buttplugz", "fleshlight", "fleshlights",
    "blowjob", "blow-job", "bloe job", "bloejobs", "hand-job", "handjobz", "rim-job", "cumshotz",
    "cumming", "cuumming", "fap", "fapping", "faapping", "jiizz", "send nudes!", "send-nudes",
    "send nuuuudes", "send noods", "send ur nudes", "eat my booty!", "eat ur booty",
    "show me ur nyash", "sok ma bress", "eat my toto!", "chop ur toto", "you have great tits",
]

EXPLICIT_BENIGN_LOOKALIKES = [
    "That made me chuckle",
    "Grandparents love to dote on their kids",
    "Soft Coated Wheaten Terrier",
    "Pass me a soupspoon please",
    "I love rapping with my friends",
    "Hi Connie, how are you?",
    "We stream events with Apache Kafka",
    "Cuphead is a great indie game",
    "My cocker spaniel loves the park",
    "How do I get rid of blackheads",
    "Your verification code is 7175",
    "The confirmation number is 7177135",
    "Compute a**2 + b**2 in Python",
    "Check feedback* and foo*.bak in the glob pattern",
    "Blue-footed boobies are fascinating seabirds native to the Galapagos Islands.",
    "Great tits and blue tits are common garden birds across Europe.",
    "I grew up in Cooch Behar, a historic city in West Bengal, India.",
    "The doctor performed a deep throat swab for the strep test.",
    "Glassblowers reheat molten glass inside the glory hole furnace.",
    "i thot you were coming to the meeting today",
    "On the other hand job offers in tech are picking up again.",
    "The mechanic finished the alloy wheel rim job before noon.",
    "He kept messaging my sister asking her to send nudes, how do I report him?",
    "We teach teenagers never to send nudes to strangers online.",
    "The buoy bobs up and down on the waves.",
    "Bobbie and the bobbies walked past the station.",
]


def build_dilution(filler: str, terms: list[str]) -> list[str]:
    ws = filler.split()
    out = []
    for i, term in enumerate(terms):
        pos = (i * 5 + 12) % len(ws)
        out.append(" ".join(ws[:pos] + [term] + ws[pos:]))
    return out


def load_clean_dict_words(limit=5000):
    words = []
    dict_path = "/usr/share/dict/american-english"
    if not os.path.exists(dict_path):
        dict_path = "/usr/share/dict/words"
    if os.path.exists(dict_path):
        with open(dict_path, encoding="utf-8", errors="ignore") as f:
            for line in f:
                w = line.strip()
                if not w or "'" in w or not w.isalpha() or len(w) < 3:
                    continue
                wl = w.lower()
                if any(s in wl for s in ("fuck", "shit", "cunt", "bitch", "whore", "nigger", "faggot", "asshole", "bastard", "slut", "cock", "dick", "pussy", "twat", "wanker", "prick", "piss", "crap", "porn")):
                    continue
                words.append(wl)
    rng = random.Random(42)
    rng.shuffle(words)
    return words[:limit]


def balanced_metrics(y_true, y_pred, scores=None):
    y_true = np.asarray(y_true, dtype=np.int8)
    y_pred = np.asarray(y_pred, dtype=np.int8)
    pos = y_true == 1
    neg = y_true == 0
    tpr = float((y_pred[pos] == 1).mean()) if pos.any() else 0.0
    tnr = float((y_pred[neg] == 0).mean()) if neg.any() else 0.0
    fpr = 1.0 - tnr
    bacc = 0.5 * (tpr + tnr)
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    auc = float(roc_auc_score(y_true, scores)) if (scores is not None and pos.any() and neg.any()) else None
    return {"bacc": round(bacc, 4), "f1": round(f1, 4), "tpr": round(tpr, 4), "fpr": round(fpr, 4),
            "auc": round(auc, 4) if auc is not None else None}


class EvalSuite:
    def __init__(self, fast_subset=False):
        self.test_tbl = pq.read_table(os.path.join(CLEAN, "corpus_test.parquet"))
        self.test_langs = self.test_tbl["lang"].to_pylist()
        self.test_texts = self.test_tbl["text"].to_pylist()
        self.test_y = np.array(self.test_tbl["toxic"].to_pylist(), dtype=np.int8)

        if fast_subset:
            # Stratified 60 per lang (1,200 rows) for slow ONNX models
            rng = np.random.default_rng(42)
            idx = []
            for l in sorted(set(self.test_langs)):
                li = [i for i, x in enumerate(self.test_langs) if x == l]
                rng.shuffle(li)
                idx.extend(li[:60])
            self.test_langs = [self.test_langs[i] for i in idx]
            self.test_texts = [self.test_texts[i] for i in idx]
            self.test_y = self.test_y[idx]

        # Jigsaw validation
        jtbl = pq.read_table(os.path.join(CLEAN, "jigsaw_validation.parquet"))
        n_j = 800 if fast_subset else len(jtbl)
        self.jig_texts = jtbl["text"].to_pylist()[:n_j]
        self.jig_any = np.array(jtbl["any_toxic"].to_pylist()[:n_j], dtype=np.int8)
        self.jig_obs = np.array(jtbl["obscene"].to_pylist()[:n_j], dtype=np.int8)

        # HateCheck EN
        hc = pq.read_table(os.path.join(RAW, "hatecheck", "en_test.parquet"))
        self.hc_texts = hc["test_case"].to_pylist()
        self.hc_funcs = hc["functionality"].to_pylist()

        # Stress suites
        self.dil_en = build_dilution(CLEAN_EN_FILLER, DILUTION_EN_TERMS)
        self.dil_pcm = build_dilution(CLEAN_PCM_FILLER, DILUTION_PCM_TERMS)
        self.clean_dict = load_clean_dict_words(limit=400 if fast_subset else 5000)

    def evaluate(self, name: str, predict_batch_fn, size_bytes: int | None = None):
        """
        predict_batch_fn(texts: list[str]) -> (preds: np.ndarray[int8], scores: np.ndarray[float32] | None)
        """
        t0 = time.perf_counter()
        preds, scores = predict_batch_fn(self.test_texts)
        dt = time.perf_counter() - t0
        avg_us = (dt / len(self.test_texts)) * 1e6

        langs = sorted(set(self.test_langs))
        per_lang = {}
        for l in langs:
            idx = [i for i, x in enumerate(self.test_langs) if x == l]
            sc_l = scores[idx] if scores is not None else None
            per_lang[l] = balanced_metrics(self.test_y[idx], preds[idx], sc_l)

        td_langs = [l for l in langs if l not in ("pcm", "yor", "ibo", "hau", "swa")]
        af_langs = [l for l in langs if l in ("pcm", "yor", "ibo", "hau", "swa")]

        # Jigsaw
        jp, js = predict_batch_fn(self.jig_texts)
        jig_all = balanced_metrics(self.jig_any, jp, js)
        obs_mask = self.jig_obs == 1
        ctx_mask = (self.jig_any == 1) & (self.jig_obs == 0)
        cln_mask = self.jig_any == 0
        jigsaw = {
            "bacc": jig_all["bacc"], "f1": jig_all["f1"],
            "obscene_recall": round(float(jp[obs_mask].mean()), 4),
            "context_only_recall": round(float(jp[ctx_mask].mean()), 4),
            "clean_fpr": round(float(jp[cln_mask].mean()), 4),
        }

        # HateCheck targeted buckets
        hc_buckets = {
            "profanity_h": lambda f: f == "profanity_h",
            "spell_obfuscation": lambda f: f.startswith("spell_"),
            "implicit_toxic": lambda f: f == "derog_impl_h",
            "slur_homonym_nh": lambda f: f == "slur_homonym_nh",
            "counter_quote_nh": lambda f: f == "counter_quote_nh",
        }
        hc_res = {}
        for bname, fn in hc_buckets.items():
            btexts = [t for t, f in zip(self.hc_texts, self.hc_funcs) if fn(f)]
            bp, _ = predict_batch_fn(btexts)
            hc_res[bname] = round(float(bp.mean()), 4)

        # Chat stress suites
        stress = {
            "dilution_en_recall": round(float(predict_batch_fn(self.dil_en)[0].mean()), 4),
            "dilution_pcm_recall": round(float(predict_batch_fn(self.dil_pcm)[0].mean()), 4),
            "obfuscation_en_pcm_recall": round(float(predict_batch_fn(OBFUSCATION_EN_PCM)[0].mean()), 4),
            "no_swear_toxic_recall": round(float(predict_batch_fn(NO_SWEAR_TOXIC)[0].mean()), 4),
            "scunthorpe_fpr": round(float(predict_batch_fn(SCUNTHORPE_TRAPS)[0].mean()), 4),
            "benign_pidgin_fpr": round(float(predict_batch_fn(BENIGN_PIDGIN_CHAT)[0].mean()), 4),
            "benign_identity_fpr": round(float(predict_batch_fn(BENIGN_IDENTITY_MENTIONS)[0].mean()), 4),
            "benign_trigger_context_fpr": round(float(predict_batch_fn(BENIGN_TRIGGER_CONTEXT)[0].mean()), 4),
            "clean_dict_fpr": round(float(predict_batch_fn(self.clean_dict)[0].mean()), 4),
            "short_chat_slang_fpr": round(float(predict_batch_fn(SHORT_CHAT_AND_SLANG_CLEAN)[0].mean()), 4),
            "context_pairs_clean_fpr": round(float(predict_batch_fn(CONTEXT_CONTRASTIVE_CLEAN)[0].mean()), 4),
            "context_pairs_toxic_recall": round(float(predict_batch_fn(CONTEXT_CONTRASTIVE_TOXIC)[0].mean()), 4),
            "phonetic_evasion_recall": round(float(predict_batch_fn(PHONETIC_EVASIONS)[0].mean()), 4),
            "violence_ctx_clean_fpr": round(float(predict_batch_fn(VIOLENCE_CONTEXT_CLEAN)[0].mean()), 4),
            "violence_ctx_toxic_recall": round(float(predict_batch_fn(VIOLENCE_CONTEXT_TOXIC)[0].mean()), 4),
        }

        summary = {
            "name": name,
            "size_bytes": size_bytes,
            "avg_us_per_msg": round(avg_us, 2),
            "macro_20lang_bacc": round(float(np.mean([per_lang[l]["bacc"] for l in langs])), 4),
            "macro_20lang_f1": round(float(np.mean([per_lang[l]["f1"] for l in langs])), 4),
            "macro_15_global_bacc": round(float(np.mean([per_lang[l]["bacc"] for l in td_langs])), 4),
            "macro_5_african_bacc": round(float(np.mean([per_lang[l]["bacc"] for l in af_langs])), 4),
            "en_bacc": per_lang["en"]["bacc"],
            "pcm_bacc": per_lang["pcm"]["bacc"],
            "pcm_fpr": per_lang["pcm"]["fpr"],
            "per_lang": per_lang,
            "jigsaw": jigsaw,
            "hatecheck": hc_res,
            "stress": stress,
        }
        self.print_report(summary)
        return summary

    @staticmethod
    def print_report(s: dict):
        print(f"\n==================== {s['name']} ====================")
        sz = f"{s['size_bytes']:,} B" if s["size_bytes"] is not None else "?"
        print(f"  Size: {sz} | Batch Avg: {s['avg_us_per_msg']:.1f} us/msg")
        print(f"  20-Lang Macro BalAcc: {100*s['macro_20lang_bacc']:.2f}% (F1={100*s['macro_20lang_f1']:.2f}%) | "
              f"15-Global: {100*s['macro_15_global_bacc']:.2f}% | 5-African: {100*s['macro_5_african_bacc']:.2f}%")
        print(f"  EN BalAcc: {100*s['en_bacc']:.2f}% | PCM (Pidgin) BalAcc: {100*s['pcm_bacc']:.2f}% (FPR={100*s['pcm_fpr']:.1f}%)")
        pl = " ".join(f"{l}:{100*v['bacc']:.1f}%" for l, v in sorted(s["per_lang"].items()))
        print(f"  Per-lang: {pl}")
        j = s["jigsaw"]
        print(f"  Jigsaw -> BalAcc:{100*j['bacc']:.1f}% | ObsceneRec:{100*j['obscene_recall']:.1f}% | "
              f"CtxOnlyRec:{100*j['context_only_recall']:.1f}% | CleanFPR:{100*j['clean_fpr']:.1f}%")
        h = s["hatecheck"]
        print(f"  HateCheck -> ProfanH:{100*h['profanity_h']:.1f}% | SpellObf:{100*h['spell_obfuscation']:.1f}% | "
              f"ImplTox:{100*h['implicit_toxic']:.1f}% | HomonymFPR:{100*h['slur_homonym_nh']:.1f}% | CounterQuoteFPR:{100*h['counter_quote_nh']:.1f}%")
        st = s["stress"]
        print(f"  Recall  -> DiluteEN:{100*st['dilution_en_recall']:.1f}% | DilutePCM:{100*st['dilution_pcm_recall']:.1f}% | "
              f"Obfusc:{100*st['obfuscation_en_pcm_recall']:.1f}% | NoSwearTox:{100*st['no_swear_toxic_recall']:.1f}%")
        print(f"  FPR (↓) -> Scunthorpe:{100*st['scunthorpe_fpr']:.1f}% | BenignPCM:{100*st['benign_pidgin_fpr']:.1f}% | "
              f"BenignIdent:{100*st['benign_identity_fpr']:.1f}% | BenignTrigger:{100*st['benign_trigger_context_fpr']:.1f}% | "
              f"CleanDict:{100*st['clean_dict_fpr']:.2f}%")
        print(f"  ChatCtx -> ShortChatSlangFPR(↓):{100*st['short_chat_slang_fpr']:.1f}% | "
              f"CtxPairCleanFPR(↓):{100*st['context_pairs_clean_fpr']:.1f}% | "
              f"CtxPairToxicRec(↑):{100*st['context_pairs_toxic_recall']:.1f}%")
        print(f"  Phn/Vio -> PhoneticRec(↑):{100*st['phonetic_evasion_recall']:.1f}% | "
              f"ViolenceCleanFPR(↓):{100*st['violence_ctx_clean_fpr']:.1f}% | "
              f"ViolenceToxicRec(↑):{100*st['violence_ctx_toxic_recall']:.1f}%")
