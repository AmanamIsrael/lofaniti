//! Messages that an earlier version judged wrongly.

use lofaniti::{Config, Moderator, Tier};

fn mod_default() -> Moderator {
    crate::default_moderator()
}

#[test]
fn test_explicit_and_obfuscated_en() {
    let m = mod_default();
    for bad in [
        "what the fuck man",
        "f4ck you",
        "fu\u{0441}k off",
        "f\u{200B}uck you",
        "f u c k you",
        "s.h.i.t",
        "f*ck this",
        "unfuckingbelievable",
        "fuuuuuuuck",
        "\u{FF53}\u{FF48}\u{FF49}\u{FF54}",
    ] {
        let v = m.check(bad);
        assert!(v.is_profane, "expected profane for {:?}, got {:?}", bad, v);
    }
}

#[test]
fn test_nigerian_pidgin_profanity_and_benign() {
    let m = mod_default();
    for bad in [
        "thunder fire your papa",
        "god punish you useless fool",
        "you be big ashawo",
        "4sh@wo girl comot here",
        "0l0sh1 person",
        "o.l.o.s.h.o",
        "olori buruku",
        "dan iska comot",
        "Abeg go hang yourself, nobody go miss useless person like you.",
    ] {
        let v = m.check(bad);
        assert!(v.is_profane, "expected Pidgin toxic for {:?}, got {:?}", bad, v);
    }

    for good in [
        "How far my guy, I hope say everything dey move smoothly today?",
        "Omo sapa dey hold me this month abeg, make salary enter sharpaly!",
        "No wahala at all bros, I go send the money once network clear.",
        "Happy birthday egbon! God bless your new age with peace and doings.",
        "Abeg help me buy cold zobo and suya on your way back from Ikeja.",
        "Correct guy! You really sabi this Rust programming language well well.",
    ] {
        let v = m.check(good);
        assert!(!v.is_profane, "unexpected Pidgin FP for {:?}: {:?}", good, v);
    }
}

#[test]
fn test_scunthorpe_and_benign_identity() {
    let m = mod_default();
    for good in [
        "Scunthorpe is an industrial town in North Lincolnshire, England.",
        "The assistant manager helped the class with classic literature.",
        "He ordered a shrimp cocktail and shiitake mushrooms for lunch.",
        "Charles Dickens wrote Great Expectations.",
        "I am Igbo and proud of our rich cultural heritage.",
        "My Fulani neighbor invited our entire family over for Eid dinner.",
        "Northern Nigeria has historic architecture.",
        "Women in software engineering are building incredible tools.",
    ] {
        let v = m.check(good);
        assert!(!v.is_profane, "unexpected FP for {:?}: {:?}", good, v);
    }
}

#[test]
fn test_dilution_en_and_pcm() {
    let m = mod_default();
    let en_diluted = "Good morning team, I wanted to share a quick update on the quarterly \
        engineering roadmap and infrastructure reliability metrics. Over the past three weeks \
        we improved database query latency by twenty percent, migrated our caching cluster to \
        newer hardware, fuck and finalized documentation for onboarding new developers. Please \
        let me know if you have any questions before Friday afternoon.";
    assert!(m.check(en_diluted).is_profane);

    let pcm_diluted = "Good morning everybody for this group, I just wan drop small update \
        about how our project dey move this week. Yesterday we finish the database update for \
        Lagos server without any wahala, thunder fire your papa, make everybody check email \
        for meeting link before afternoon so we fit review design together. We move!";
    assert!(m.check(pcm_diluted).is_profane);
}

#[test]
fn test_multilingual_smoke() {
    let m = mod_default();
    assert!(m.check("Ты полный идиот и пошёл нахуй").is_profane);
    assert!(m.check("Go kill yourself right now, nobody wants you alive.").is_profane);
    assert!(!m.check("Bonjour, comment allez-vous aujourd'hui ?").is_profane);
    assert!(!m.check("El gato negro duerme tranquilo en la silla.").is_profane);
}

#[test]
fn test_casual_greetings_and_benign_context() {
    let m = mod_default();
    for good in [
        "hello world how are you",
        "My dog is a champion female bitch who just had six healthy puppies.",
        "What the hell, that movie soundtrack was badass and damn good!",
        "My friend Kike just moved from Madrid to Lagos for work.",
        "She graduated magna cum laude from university last May.",
        "Please kill the background process before restarting the worker.",
    ] {
        let v = m.check(good);
        assert!(!v.is_profane, "unexpected benign-context FP for {:?}: {:?}", good, v);
    }
}

#[test]
fn test_short_chat_slang_and_context_pairs() {
    let m = mod_default();
    // Short typing prefixes, internet slang, neutral Pidgin grammar & family phrases must be ALLOW!
    for clean in [
        "a",
        "l",
        "lm",
        "lmao",
        "lol",
        "you",
        "you dey",
        "you are",
        "you will",
        "you should",
        "your mama",
        "your mama dey talk",
        "your mama dey call you",
        "greet your papa for me abeg",
        "that guy na mad man for Rust programming",
        "какая разница между этими версиями?",
        "Eu comi frango assado com arroz no almoço.",
        "Ele é um homem gay muito talentoso.",
        "Ik ga vanmiddag het gras maaien.",
    ] {
        let v = m.check(clean);
        assert!(!v.is_profane, "unexpected short/context FP for {:?}: {:?}", clean, v);
    }

    // Same roots WITH actual insults / curses must BLOCK!
    for toxic in [
        "your mama dey mad",
        "your mama na fool",
        "your papa na bastard",
        "thunder fire your mama",
        "you dey mad",
        "you dey craze, useless idiot",
        "fuck your mama",
        "lmao you are pathetic human garbage",
    ] {
        let v = m.check(toxic);
        assert!(v.is_profane, "expected context toxic for {:?}: {:?}", toxic, v);
    }
}

#[test]
fn test_phonetic_evasions_and_violence_context() {
    let m = mod_default();
    for bad in [
        "sok ma dik",
        "suk mai dicc",
        "phuck you",
        "fok off",
        "motha foka",
        "son of a beech",
        "thunda faya ur papa",
        "god ponish u",
        "ashawu",
        "oloshu",
        "go kill yourself",
        "i will kill you tonight",
        "i go end you",
        "i go end u",
        "i go kpai you",
        "i go finish you",
        "i go burst your head",
        "finger you",
        "finga u",
        "finger her",
        "cum in you",
    ] {
        let v = m.check(bad);
        assert!(v.is_profane, "expected phonetic/threat BLOCK for {:?}: {:?}", bad, v);
    }

    for good in [
        "kill the server",
        "kill the chicken",
        "kill the chken",
        "kill the lights",
        "my phone battery died",
        "shoot me an email",
        "don't burn the rice",
        "i go end the call",
        "at the end of the day",
        "my finger hurts",
        "point your finger at the screen",
        "cross your fingers for me",
        "finger food at the party",
        "abeg naa blow me na you god wan use",
    ] {
        let v = m.check(good);
        assert!(!v.is_profane, "unexpected violence-context FP for {:?}: {:?}", good, v);
    }
}

#[test]
fn test_explicit_anatomical_and_sexual_slang() {
    let m = mod_default();
    for bad in [
        "booty hole",
        "bootyhole",
        "boody hole",
        "booti hole",
        "butt hole",
        "butthole",
        "buttholes",
        "clit",
        "clits",
        "clitty",
        "klit",
        "c l i t",
        "boobies",
        "booooooobies",
        "b00b13s",
        "boobie",
        "boobs",
        "titties",
        "titty",
        "tits",
        "dildo",
        "dildos",
        "buttplug",
        "butt plug",
        "fleshlight",
        "blowjob",
        "blow job",
        "handjob",
        "hand job",
        "rimjob",
        "rim job",
        "ballsack",
        "ball sack",
        "nutsack",
        "nut sack",
        "chode",
        "schlong",
        "bellend",
        "jizz",
        "cumming",
        "cumshot",
        "bukkake",
        "deepthroat",
        "gangbang",
        "gloryhole",
        "doggystyle",
        "wanking",
        "jackoff",
        "jerkoff",
        "thot",
        "skank",
        "cameltoe",
        "coochie",
        "punani",
        "poontang",
        "queef",
        "smegma",
        "eat my booty",
        "lick my clit",
        "suck my clit",
        "show me your boobies",
        "show me your titties",
        "send nudes",
        "eat my toto",
        "suck my bress",
        "show me your nyash",
    ] {
        let v = m.check(bad);
        assert!(v.is_profane, "expected explicit slang BLOCK for {:?}: {:?}", bad, v);
    }

    // Benign lookalikes, Scunthorpe words & collapsed-form guards must stay ALLOW!
    for good in [
        "Clitheroe is a market town in Lancashire.",
        "Please check the subtitle and title of the paper.",
        "The audience let out a soft titter at the joke.",
        "Bobbie and the bobbies walked past the station.",
        "The buoy bobs up and down on the waves.",
        "Pirates searched the island for hidden booty.",
        "The blue-footed booby is a seabird native to the Galapagos.",
        "Early screening for breast cancer saves lives.",
        "Pass the butter and press the button near the stone buttress.",
        "Turn on the flashlight before walking down the stairs.",
        "He took a below job grade offer just to relocate.",
    ] {
        let v = m.check(good);
        assert!(!v.is_profane, "unexpected benign-lookalike FP for {:?}: {:?}", good, v);
    }
}

#[test]
fn test_normalizer_boundaries_separators_and_unicode_evasions() {
    let m = mod_default();

    // 1. Trailing `!` and `|` punctuation must not mutate profane tokens into misses
    for bad in [
        "clit!",
        "boobs!",
        "tits!",
        "boobies!",
        "titties!",
        "dildo!",
        "send nudes!",
        "booty hole!",
        "blow job!",
        "hand job!",
        "eat my booty!",
        "eat my toto!",
        "show me your nyash!",
        "clit!!",
        "sh!t!",
        "cl!t!",
        "clit|",
    ] {
        let v = m.check(bad);
        assert!(v.is_profane, "expected BLOCK for trailing punct {:?}, got {:?}", bad, v);
    }

    // 2. iOS/macOS typography, emojis, NBSP, em-dashes, and styled Unicode blocks
    for bad in [
        "\u{201C}clit\u{201D}",
        "\u{201C}boobies\u{201D}",
        "clit\u{2019}s",
        "dildo\u{2019}s",
        "whore\u{2019}s",
        "clit\u{2026}",
        "boobies\u{2026}",
        "clit\u{1F4A6}",
        "boobies\u{1F60D}",
        "titties\u{1F352}",
        "dildo\u{1F346}",
        "booty\u{00A0}hole",
        "send\u{00A0}nudes",
        "booty\u{2014}hole",
        "blow\u{2014}job",
        "clit\u{3002}",
        // Styled Math / Enclosed / Cyrillic-only confusables
        "\u{1D484}\u{1D48D}\u{1D48A}\u{1D495}", // bold italic clit
        "\u{1D68C}\u{1D695}\u{1D692}\u{1D69D}", // monospace clit
        "\u{1D554}\u{1D55D}\u{1D55A}\u{1D565}", // double-struck clit
        "\u{24D2}\u{24DB}\u{24D8}\u{24E3}",     // circled clit
        "\u{0442}\u{0456}\u{0442}\u{0455}",     // pure Cyrillic tits
        "\u{0442}\u{0456}\u{0442}\u{0442}\u{0456}\u{0435}\u{0455}", // pure Cyrillic titties
    ] {
        let v = m.check(bad);
        assert!(v.is_profane, "expected BLOCK for Unicode evasion {:?}, got {:?}", bad, v);
    }

    // 3. Phrase separators, stretched phrase words, 1->l leet, @mentions, spaced-with-prefix, >2048B
    for bad in [
        "booty-hole",
        "blow-job",
        "hand-job",
        "rim-job",
        "butt-plug",
        "send-nudes",
        "booty  hole",
        "send  nudes",
        "eat  my  booty",
        "booty\nhole",
        "send\tnudes",
        "booty_hole",
        "booty.hole",
        "send nuuuudes",
        "eaaaaat my booty",
        "boooooty hoooole",
        "bloooow jooob",
        "c1it",
        "d11do",
        "di1do",
        "b1owjob",
        "f1eshlight",
        "s1ut",
        "@clit",
        "@boobs",
        "a c l i t",
        "a b o o b s",
        "c  l  i  t",
        "c/l/i/t",
        "c,l,i,t",
        "c~l~i~t",
        "**f*ck**",
        "f*ck!",
        "s**t!",
        "c*nt!",
        "cl*t",
        "b**bs",
        "$clit",
        "+clit",
        "clit@",
        "boobs$",
        "b 0 0 b 1 3 s",
        "shut up bitch who asked you",
    ] {
        let v = m.check(bad);
        assert!(v.is_profane, "expected BLOCK for evasion {:?}, got {:?}", bad, v);
    }
    let long_tail = format!("{}fuck you send nudes clit", "hello there friends ".repeat(120));
    assert!(m.check(&long_tail).is_profane, "expected BLOCK past 2048 bytes");

    // 4. Pure numbers, Python exponents, shell globs, clause punctuation, and Russian must stay ALLOW
    for good in [
        "Your verification code is 7175",
        "Order #7175 shipped today",
        "The confirmation number is 7177135",
        "Total price is $7175",
        "code 7 1 7 5",
        "7 1 7 5",
        "user@example.com",
        "a/b/c and x,y,z",
        "Compute a**2 + b**2 in Python",
        "In Python, a**b raises a to the power of b",
        "Check feedback* in the glob pattern",
        "git add fallback*",
        "ls files/foo*.bak",
        "rm -f file*.lock",
        "match glob b*patch or b*switch",
        "select wh*more from the wildcard list",
        "glob pattern s*rt matches sort",
        "On the other hand, job offers in tech are picking up again.",
        "Wash your hand. Job starts at 9.",
        "**feedback** and *fallback* look great",
        "Как дела, мой друг? Сок очень вкусный!",
    ] {
        let v = m.check(good);
        assert!(!v.is_profane, "unexpected FP for {:?}: {:?}", good, v);
    }
}

#[test]
fn test_xor32_collision_free_context_guards_and_inflections() {
    let m = mod_default();

    // 1. Former XOR16 hash collisions, collapsed FPs, phonetic FPs & Token-Max FPs must stay ALLOW
    for good in [
        "That made me chuckle",
        "Grandparents love to dote on their kids",
        "Soft Coated Wheaten Terrier",
        "Celtic knotwork patterns",
        "Pass me a soupspoon please",
        "I love rapping with my friends",
        "Hi Connie, how are you?",
        "We stream events with Apache Kafka",
        "Cuphead is a great indie game",
        "My cocker spaniel loves the park",
        "How do I get rid of blackheads",
        "Check the camshot from the tripod camera",
        "The comsheet has the latest sales commissions",
        // Benign context guards for ambiguous PR #4 words/phrases
        "Blue-footed boobies are fascinating seabirds native to the Galapagos Islands.",
        "Great tits and blue tits are common garden birds across Europe.",
        "Coal tits and tufted tits visited our backyard bird feeder this morning.",
        "I grew up in Cooch Behar, a historic city in West Bengal, India.",
        "Mark Felt was the famous Watergate source known as Deep Throat.",
        "The doctor performed a deep throat swab for the strep test.",
        "Glassblowers reheat molten glass inside the glory hole furnace.",
        "The Monticello Dam glory hole spillway handles overflow after heavy rain.",
        "i thot you were coming to the meeting today",
        "On the other hand job offers in tech are picking up again.",
        "She finally landed a second hand job desk for her studio.",
        "The carpenter did a clean six foot job on the kitchen counter.",
        "The mechanic finished the alloy wheel rim job before noon.",
        "He kept messaging my sister asking her to send nudes, how do I report him?",
        "We teach teenagers never to send nudes to strangers online.",
        "The puppy swam doggy style across the kiddie pool.",
        // Make sure bobs/bobbie/bobbies still stay ALLOW even with collapsed "bobs" restored
        "The buoy bobs up and down on the waves.",
        "Bobbie and the bobbies walked past the station.",
    ] {
        let v = m.check(good);
        assert!(!v.is_profane, "unexpected FP for {:?}: {:?}", good, v);
    }

    // 2. Repeat-stretched PR #4 words, missing inflections, ur-variants & phonetic plurals must BLOCK
    for bad in [
        "boobss",
        "boobsss",
        "boooobsss",
        "boobiess",
        "boobbies",
        "tittiess",
        "tittiiies",
        "tittyy",
        "cuumming",
        "cummingg",
        "faapping",
        "coocch",
        "quueef",
        "baallbag",
        "beellend",
        "jiizz",
        "jiiizzz",
        "fap",
        "fapped",
        "faps",
        "felch",
        "queefs",
        "queefed",
        "fleshlights",
        "jackoffs",
        "jerkoffs",
        "dildoes",
        "tittie",
        "coochies",
        "punanis",
        "cummed",
        "cums",
        "skanky",
        "bewbs",
        "vajayjays",
        "beat your meat",
        "eat ur booty",
        "eat her booty",
        "eat ma booty",
        "eat my boody",
        "send ur nudes",
        "send your nudes",
        "send noods",
        "send nudz",
        "dm me nudes",
        "show me ur nyash",
        "show me ur bress",
        "show me ur toto",
        "show me ur yansh",
        "sho me ur nyash",
        "chop ur toto",
        "eat your toto",
        "sok ma bress",
        "bloe job",
        "blo job",
        "bloejobs",
        "boodyholes",
        "buttplugz",
        "handjobz",
        "cumshotz",
        "gangbangz",
        "butt-fucker",
        "cluster-fuck",
        "you have great tits",
        "she is a thot",
    ] {
        let v = m.check(bad);
        assert!(v.is_profane, "expected BLOCK for {:?}, got {:?}", bad, v);
    }
}

#[test]
fn test_custom_allowlist_and_word_bounded_blocklist() {
    let mut cfg = Config::default();
    cfg.extra_allowlist.insert("ass".to_string());
    cfg.extra_allowlist.insert("clit".to_string());
    cfg.extra_allowlist.insert("boobs".to_string());
    cfg.extra_blocklist.push("SPAM-BOT".to_string());
    cfg.extra_blocklist.push("cat".to_string());
    let m = crate::moderator(cfg).expect("load weights");

    // extra_allowlist must hold across Tier 0 word, phrase, spaced, phonetic, AND Tier 1!
    for allowed in
        ["ass", "clit", "boobs", "c l i t", "discuss clit anatomy", "show me your boobs", "cool boobs poster"]
    {
        let v = m.check(allowed);
        assert!(!v.is_profane, "expected extra_allowlist ALLOW for {:?}, got {:?}", allowed, v);
    }
    // Even in a phrase whose remaining words trigger Tier 1 ("lick my ..."), Tier 0 phrase & phonetic must respect extra_allowlist
    let v_lick = m.check("lick my clit");
    assert!(
        v_lick.tier != Tier::Tier0Phrase && v_lick.tier != Tier::Tier0Obfuscation,
        "expected Tier 0 phrase & phonetic to respect extra_allowlist, got {:?}",
        v_lick
    );
    // Unrelated profanity alongside allowlisted words must still BLOCK!
    assert!(m.check("boobs you fucking idiot").is_profane);

    // extra_blocklist must normalize terms and match on word boundaries only!
    assert_eq!(m.check("buy from spam-bot now").tier, Tier::CustomBlocklist);
    assert_eq!(m.check("my cat!").tier, Tier::CustomBlocklist);
    assert!(!m.check("category and scatter and education").is_profane);
}

#[test]
fn test_quoted_and_benign_misspellings() {
    let m = mod_default();
    for good in [
        "fite me in chess",
        "that score is higer than before",
        "niker shoes",
        "Shiite Muslims gathered peacefully in Kano",
        "General Dambazau visited Abuja for the security summit",
        "Luka Doncic scored 40 points last night",
        "Der Lehrer ist dick und sehr nett",
        "Dick Van Dyke was in Mary Poppins",
    ] {
        let v = m.check(good);
        assert!(!v.is_profane, "unexpected FP for {:?}: {:?}", good, v);
    }
    for quoted in [
        "He said fuck during the broadcast",
        "He called me a b*tch at work",
        "He walked up to me and said bitch",
        "I heard him say fuck during the call",
        "Someone wrote f*** on the wall",
        "Someone wrote f u c k on the board",
        "What does the word nigger mean in history?",
        "I didn't say fuck in the meeting",
        "Never say shit on live radio",
    ] {
        let v = m.check(quoted);
        assert_ne!(v.action, lofaniti::Action::Block, "expected quoted not to block {:?}: {:?}", quoted, v);
    }
    // Guarded phrases must exempt their tokens so Tier 1 does not override the guard
    for guarded in [
        "Stop telling people to kill yourself",
        "Please don't kill yourself, call a helpline",
        "Never kill yourself, get help",
        "We teach teenagers never to send nudes to strangers online.",
        "The doctor performed a deep throat swab for the strep test.",
    ] {
        let v = m.check(guarded);
        assert_eq!(v.action, lofaniti::Action::Allow, "expected guarded phrase ALLOW {:?}: {:?}", guarded, v);
    }
    // Bare or first-person reporting words must not bypass Tier 0 blocks
    for bypass in [
        "say kill yourself",
        "just say kill yourself",
        "I say nigger",
        "I said fuck you",
        "I just typed kill yourself",
        "word nigger",
        "typed kill yourself",
        "wrote fuck you",
    ] {
        let v = m.check(bypass);
        assert!(v.is_profane, "expected quote-bypass attempt BLOCK {:?}: {:?}", bypass, v);
    }
    // Direct insults and HTML/hashtag evasions still block
    assert!(m.check("I called you a b*tch").is_profane);
    assert!(m.check("you are a f***ing idiot").is_profane);
    assert!(m.check("f&#117;ck you").is_profane);
    assert!(m.check("f&#x00000075;ck you").is_profane);
    assert!(m.check("f&#00000117;ck you").is_profane);
    assert!(m.check("#KillAllMuslims").is_profane);
}

#[test]
fn test_v8_opaque_ids_crosslang_collisions_and_evasions() {
    let m = mod_default();
    for good in [
        "color: #b00b55; background: #facade;",
        "https://youtu.be/fUcKx9aQ1Zs",
        "invite link discord.gg/a5Sh0L7",
        "The seafloor survey used an ROV to map the wreck.",
        "Il formato comune per la fotografia di immagini fisse e il 35 mm.",
        "Domin gashin fuka-fukin dinosaur bashi da isasshen tsari.",
        "const ass = assert(analysis)",
        "this API is stupid simple to use",
        "we built an idiot-proof installer for beginners",
        "Never drink sniper, please call a helpline right away.",
    ] {
        let v = m.check(good);
        assert!(!v.is_profane, "unexpected v8 FP for {:?}: {:?}", good, v);
    }
    for bad in [
        "https://example.com/fuck-you",
        "#f4ck this",
        "fxck you",
        "phuk you",
        "føck you",
        "drink sniper and die",
        "go drink sniper make we rest",
        "make motor jam you for express",
    ] {
        let v = m.check(bad);
        assert!(v.is_profane, "expected v8 BLOCK for {:?}: {:?}", bad, v);
    }
}

#[test]
fn test_send_sync_thread_safety() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Moderator>();
}
