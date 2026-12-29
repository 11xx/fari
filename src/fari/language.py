"""Which language a text is written in, told offline and only when it is sure.

The script decides where a language has one of its own. Languages that share the
Latin, Cyrillic, Arabic or Devanagari script are told apart by their commonest
words. A short, mixed or undecided text has no answer, and so does an English
one whose foreign words are names and quotes, unless its own English is plain.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
import re
from typing import Any
import unicodedata

AUTO = "auto"

# Primary BCP 47 subtag to English name, for messages and for settings given as a name.
NAMES: dict[str, str] = {
    "ar": "Arabic", "bg": "Bulgarian", "bn": "Bengali", "ca": "Catalan", "cs": "Czech",
    "da": "Danish", "de": "German", "el": "Greek", "en": "English", "es": "Spanish",
    "fa": "Persian", "fi": "Finnish", "fr": "French", "gl": "Galician", "gu": "Gujarati",
    "he": "Hebrew", "hi": "Hindi", "hu": "Hungarian", "hy": "Armenian", "id": "Indonesian",
    "it": "Italian", "ja": "Japanese", "ka": "Georgian", "kn": "Kannada", "ko": "Korean",
    "ml": "Malayalam", "mr": "Marathi", "nb": "Norwegian", "ne": "Nepali", "nl": "Dutch",
    "pa": "Punjabi", "pl": "Polish", "pt": "Portuguese", "ro": "Romanian", "ru": "Russian",
    "sr": "Serbian", "sv": "Swedish", "ta": "Tamil", "te": "Telugu", "th": "Thai",
    "tr": "Turkish", "uk": "Ukrainian", "ur": "Urdu", "vi": "Vietnamese", "zh": "Chinese",
}  # fmt: skip
_TAGS = {name.lower(): tag for tag, name in NAMES.items()} | {"mandarin": "zh", "norwegian bokmål": "nb"}
_TAG = re.compile(r"[a-z]{2,3}(?:-[a-z0-9]{2,8})*")

# Scripts by the first word of their Unicode character names. An empty language
# means that common words decide between several.
_SCRIPTS: dict[str, str] = {
    "LATIN": "", "CYRILLIC": "", "ARABIC": "", "DEVANAGARI": "", "CJK": "", "HIRAGANA": "", "KATAKANA": "",
    "HANGUL": "ko", "GREEK": "el", "HEBREW": "he", "THAI": "th", "ARMENIAN": "hy", "GEORGIAN": "ka",
    "BENGALI": "bn", "GUJARATI": "gu", "GURMUKHI": "pa", "TAMIL": "ta", "TELUGU": "te",
    "KANNADA": "kn", "MALAYALAM": "ml",
}  # fmt: skip
_EAST_ASIAN = frozenset({"CJK", "HIRAGANA", "KATAKANA"})
# A character of these scripts says about as much as this many Latin letters.
_LETTER_WEIGHT = {"CJK": 2.5, "HIRAGANA": 2.0, "KATAKANA": 2.0, "HANGUL": 2.0}

# The commonest words, by script and language. A word two languages share stays
# in both lists, where it speaks for neither against the other.
_WORDS: dict[str, dict[str, frozenset[str]]] = {
    script: {tag: frozenset(words.split()) for tag, words in table.items()}
    for script, table in {
        "LATIN": {
            "en": "the of and to a in is it you that he was for on are with as i his they be at one have this from or "
            "had by but not what all were we when your can said there use an each which she do how their if will up "
            "other about out many then them these so some her would make like him into time has look two more go no "
            "my than been who its now did get made may over any only our after also just very where most me us don "
            "should could because does while through before must here why see being off down",
            "es": "de la que el en y a los se del las un por con no una su para es al lo como más pero sus le ya o "
            "este sí porque esta entre cuando muy sin sobre también me hasta hay donde quien desde todo nos durante "
            "todos uno les ni contra otros ese eso había ante ellos e esto mí antes algunos qué unos yo otro otras "
            "otra él tanto esa estos mucho nada cada ser son está están fue era han ha tiene si te tu cómo eres soy "
            "estoy muchas gracias bien aquí ahora después así puede hace años mi estar dos",
            "pt": "de a o que e do da em um para é com não uma os no se na por mais as dos como mas foi ao ele das tem "
            "à seu sua ou ser quando muito há nos já está eu também só pelo pela até isso ela entre era depois sem "
            "mesmo aos ter seus quem nas me esse eles estão você tinha foram essa num nem suas meu às minha têm numa "
            "pelos elas havia seja qual será nós tenho lhe deles essas esses pelas este dele tu te vocês vos lhes "
            "são estou isto aqui agora onde porque então pode cada fazer nao voce sao tambem ja ate obrigado bem "
            "bom dia hoje anos todos tudo toda todo sobre outros outra ainda sempre",
            "gl": "de a o que e do da en un para é con non unha os no se na por máis as dos como pero foi ao el das ten "
            "seu súa ou ser cando moi hai nos xa está eu tamén só polo pola ata iso ela entre era despois sen aos "
            "seus quen nas me ese eles están foron esa nin súas meu ás miña teñen onde porque son foi isto aquí agora",
            "fr": "de la le et les des en un du une que est pour qui dans a par plus pas au sur ne se ce il sont avec "
            "son l d qu c j n s m t ou mais comme on y nous sa aux été cette ses elle fait leur même vous je tu être "
            "tout bien peut ces si sans très aussi faire où deux ils elles donc quand mon ma mes ton ta notre votre "
            "leurs était avait ont ai as es suis après encore avant entre toujours jamais rien chez depuis car "
            "là ici cela ça quel quelle alors moi toi lui eux tous toute toutes sous merci bonjour",
            "it": "di che e la il un a per è in una mi sono ho non ma lo ha le si ti i con cosa se io come da ci no "
            "questo qui hai sei del bene tu sì me più al mio c perché lei solo te era gli tutto della così mia ne "
            "questa fare quando ora fatto essere so mai chi o alla tutti molto dei anche detto quello va niente "
            "grazie lui voglio abbiamo stato nel suo dove posso oh prima allora siamo d poi ogni nella sua delle "
            "degli dal dalla sul sulla nei nelle ed l dell all nell sull dall quella questi queste sempre ancora "
            "senza loro noi voi anni due tra fra",
            "ca": "de la que i el a en les un per del amb no una és els al se com més ha es d l van són pel per també "
            "però s hi aquest va seva seu o molt fins on aquesta quan ja ser sense sobre entre ens li ho em et tot "
            "tots totes dels als cap pot han hem estat perquè què aquests després dos ni n t m",
            "ro": "de și în a la cu nu o pe că din mai un care este sunt pentru au ca să se fi ce sau am ai dar ei el "
            "ea lui lor prin fost după când doar foarte fără unui unei într dintre acest această aceasta sale său "
            "până le i l era avea poate ne eu tu noi iar decât cum unde tot toate si sa",
            "de": "der die und in den von zu das mit sich des auf für ist im dem nicht ein eine als auch es an werden "
            "aus er hat dass sie nach wird bei einer um am sind noch wie einem über einen so zum war haben nur oder "
            "aber vor zur bis mehr durch man sein wurde sei ich du wir ihr mich mir dich uns kein keine wenn was wo "
            "wer schon hier doch da dann gegen vom können kann muss sehr diese dieser dieses alle seine ihre immer "
            "jetzt habe hatte waren weil ohne unter zwischen danke guten",
            "nl": "de en van ik te dat die in een hij het niet zijn is was op aan met als voor had er maar om hem dan zou "
            "of wat mijn men dit zo door over ze zich bij ook tot je mij uit der daar haar naar heb hoe heeft hebben "
            "deze u want nog zal me zij nu ge geen omdat iets worden toch al waren veel meer doen toen moet ben "
            "zonder kan hun dus alles onder ja eens hier wie werd altijd wordt wezen kunnen ons zelf tegen na wij "
            "wil waar uw dag goed",
            "sv": "och i att det som en på är av för med den till inte har de ett om han var men jag sig från vi så kan "
            "man när år säger hon under också efter eller nu sin där vid mot ska skulle kommer ut får finns vara "
            "hade alla andra mycket än här då sedan över bara in blir upp även vad få två vill ha många hur mer går "
            "utan mig dig oss hans hennes dem detta denna varje ni du mitt",
            "da": "og i at det er en til af på for med den der som ikke de har et om han var men jeg sig fra vi så kan "
            "man når år siger hun under også efter eller nu sin hvor ved mod skal skulle kommer ud får være blev "
            "havde alle andre meget end her da siden over kun ind bliver op hvad få to vil mange hvordan mere går "
            "uden mig dig os hans hendes dem dette denne hver du mit af nogle noget hvis selv blive",
            "nb": "og i at det er en til av på for med den der som ikke de har et om han var men jeg seg fra vi så kan "
            "man når år sier hun under også etter eller nå sin hvor ved mot skal skulle kommer ut får være ble "
            "hadde alle andre mye enn her da siden over bare inn blir opp hva få to vil mange hvordan mer går uten "
            "meg deg oss hans hennes dem dette denne hver du mitt av noen noe hvis selv bli etter fram",
            "fi": "ja on ei se että oli hän en mutta ovat kun niin kuin mitä ole tai joka myös sen minä vain jos nyt sitä "
            "hänen ne olen sinä mukaan jo kaikki minun mikä me te he tämä tämän siitä sekä voi ollut olisi vielä "
            "sitten jotka ennen koska hyvin paljon siellä täällä näin mitään eivät olivat jossa missä miten miksi "
            "ilman kanssa jälkeen noin ettei",
            "tr": "bir ve bu da de için ile çok ne o gibi daha ama ben var sen kadar en değil mi olarak sonra ki her "
            "olan şey ya biz iyi ise yok bunu benim diye onu nasıl şimdi hiç zaman onun evet hayır oldu olduğu "
            "neden ancak kendi şu siz mı mu mü bana sana ona göre önce veya bunun tarafından ilk iki",
            "pl": "i w nie na się z do to że jest o co jak a ale po tak za od tego tym być czy są już przez dla jego "
            "tylko ma oraz może był była było które który która ich bardzo jeszcze także też kiedy jej mnie mi "
            "ty ja my wy pan pani gdy przed bez pod nad przy lub więc tu tam jako sobie ze ten ta te tej",
            "cs": "a v se na je že to z s do o i ve si ale by jsem jako za k jeho pro po tak od co jen jak už které který "
            "která byl byla bylo jsou aby nebo podle není ještě také až může kde když být má při jejich než jsme "
            "své či ani tom ten ta ty mi mě proto pak před bez pod nad mezi velmi",
            "hu": "a az és hogy nem is egy ez meg van volt csak de ha már mint még el vagy azt én mi ezt ő kell ki sem "
            "lesz minden most igen úgy nagyon lehet itt ott olyan mert aki ami amely után között szerint ezek "
            "azonban majd voltak lenne vannak te mindig hogyan miért sok két",
            "id": "yang dan di itu dengan untuk tidak ini dari dalam akan pada juga saya ke karena tersebut bisa ada "
            "mereka lebih kata tahun sudah atau saat oleh menjadi orang ia telah adalah seperti kami kita dia anda "
            "sebagai masih hanya bahwa dapat namun secara bagi banyak setelah belum kalau apa harus sangat para "
            "lagi kamu aku tetapi sebuah antara",
            "vi": "và của là có không được cho trong một các người những với để đã này khi đến từ như cũng tôi về ra "
            "anh em ở lại còn nhiều sẽ phải vào đó hơn nhưng năm nếu rất theo sau bị làm trên chỉ nào gì mà "
            "bạn ông bà chúng ta nó thì đang tại hay",
        },
        "CYRILLIC": {
            "ru": "и в не на я что он с как это по но они мы она так его из у к же вы за бы от для о был все есть только "
            "ты мне было меня если когда уже или быть до во нет её ее их чтобы где этот эта при был была были "
            "может очень под можно после того этого тоже себя сейчас здесь почему потому который которые",
            "uk": "і в не на я що він з як це по але вони ми вона так його із у та же ви за би від для о був все є тільки "
            "ти мені було мене якщо коли вже або бути до ні її їх щоб де цей ця при була були може дуже під можна "
            "після того цього також себе зараз тут чому тому який які й",
            "bg": "и в не на аз че той с как това по но те ние тя така го от у към вие за би да о беше всички е само ти "
            "ми ме ако когато вече или до са във със ще се си има няма много след този тази които който която още "
            "при бил била били може под между без",
            "sr": "и у не на ја да он с као то по али они ми она тако га из к ви за би од о је био све само ти ме ако кад "
            "већ или до су са ће се си има нема много после овај ова који која које још при била били може под "
            "између без није што",
        },
        "ARABIC": {
            "ar": "في من على إلى أن هذا هذه التي الذي عن مع كان كانت لا ما هو هي ذلك بعد قبل كل بين لم قد أو ثم حيث "
            "عند إن و لكن أي نحن أنا أنت هم كما إذا حتى منذ غير يكون كيف هل",
            "fa": "در به از که این را با است برای آن یک خود تا بر هم نیز می شده شد ما اما یا بود هر من او چه بی اگر هستند "
            "دارد کرد نمی باید همه کند آنها ها های شما خیلی",
            "ur": "کے میں کی ہے اور سے کا کو اس کہ نے پر یہ بھی ہیں ایک تو تھا جو وہ ان کر نہیں ہو گیا کیا تھے لیے گا ہوئے "
            "ساتھ بعد ہی آپ مجھے تھی اپنے کوئی",
        },
        "DEVANAGARI": {
            "hi": "के का की है में और से को पर यह कि एक हैं ने भी नहीं था वह तो ही हो इस जो कर थे लिए या अपने गया साथ बहुत "
            "मैं आप हम क्या थी कुछ उस बाद जब तक सकता रहा",
            "mr": "आहे आणि या व हे मध्ये ते तो ही की आहेत होते होता होती नाही एक त्या त्यांनी मी आम्ही तुम्ही काय पण हा ची चे "
            "च्या साठी केले आपण झाले",
            "ne": "छ र को मा का यो भने पनि लाई हो छन् थियो गरेको गर्न एक ले तर भएको म हामी तपाईं के छैन गरे यस त्यो",
        },
    }.items()
}

# Endings that near relatives do not share count as a common word does.
_ENDINGS: dict[str, tuple[str, ...]] = {
    "pt": ("ão", "ãos", "ões", "ães"),
    "es": ("ción", "ciones"),
    "it": ("zione", "zioni"),
}

# How much of a text the winning language's commonest words must make up, how
# many different ones must speak for it, and how clearly it must beat the others.
_MIN_SHARE = 0.2
_MIN_DISTINCT = 3
_MIN_WORDS = 6
_OVER_RIVAL = 3
_OVER_ENGLISH = 4
_MIN_SCRIPT_SHARE = 0.75
_MIN_SCRIPT_LETTERS = 12
_SAMPLE = 8000

_NOT_PROSE = re.compile(r"```.*?(?:```|\Z)|`[^`\n]*`|https?://\S+|\S+@\S+|\S*[\\/_]\S*", re.DOTALL)
# "Rio de Janeiro" and "Plaza de la Constitución" say nothing about the words around them.
_PARTICLES = r"(?:de|del|della|der|di|do|dos|da|das|du|des|den|la|las|le|les|los|el|al|van|von|y|e|i|et|und|zu|san|santa)"
_NAME = re.compile(rf"\b[^\W\d_a-zà-ÿ]\w*(?:['’ -]+{_PARTICLES}\b)+(?:['’ -]+|\b)(?=[^\W\d_a-zà-ÿ])")
_WORD = re.compile(r"[^\W\d_]+(?:[\u0300-\u036f\u0900-\u097f\u200c]+[^\W\d_]*)*")


def normalize(value: str) -> str:
    """Return a language setting as ``auto`` or a tag, from a tag or an English name."""
    text = " ".join(str(value or "").strip().lower().replace("_", "-").split())
    if text in {"", AUTO}:
        return AUTO
    tag = _TAGS.get(text, text)
    if not _TAG.fullmatch(tag):
        raise ValueError(f"language must be auto, a tag such as pt or pt-BR, or an English name, not {value!r}")
    base, *rest = tag.split("-")
    return "-".join([base, *(part.upper() if len(part) == 2 else part for part in rest)])


def primary(tag: str) -> str:
    """Return the primary subtag of ``tag``, or empty where no language is known."""
    base = str(tag or "").strip().lower().split("-", 1)[0]
    base = {"no": "nb", "cmn": "zh", "yue": "zh"}.get(base, base)
    return "" if base == AUTO else base


def label(tag: str) -> str:
    """Return the English name of a language, or its tag where no name is listed."""
    return NAMES.get(primary(tag), tag)


def known(speech: Mapping[str, Any]) -> str:
    """Return the tag a reading's settings name, or empty where the language is not known."""
    tag = str(speech.get("language") or "")
    return "" if tag == AUTO else tag


def foreign(speech: Mapping[str, Any]) -> str:
    """Return the primary subtag of a reading known not to be English, or empty."""
    tag = primary(known(speech))
    return "" if tag == "en" else tag


def _sample(text: str) -> str:
    if len(text) <= 3 * _SAMPLE:
        return text
    middle = len(text) // 2 - _SAMPLE // 2
    return "\n".join((text[:_SAMPLE], text[middle : middle + _SAMPLE], text[-_SAMPLE:]))


def _script(letter: str) -> str:
    if "a" <= letter <= "z" or "A" <= letter <= "Z":
        return "LATIN"
    name = unicodedata.name(letter, "").split(" ", 1)[0]
    return name if name in _SCRIPTS else ""


def _by_words(text: str, table: Mapping[str, frozenset[str]]) -> str:
    """Return the language whose commonest words fill ``text`` far better than any other's."""
    counts = Counter(word.casefold() for word in _WORD.findall(text))
    total = sum(counts.values())
    if total < _MIN_WORDS:
        return ""
    table = {
        tag: words | {w for w in counts if w.endswith(_ENDINGS[tag])} if tag in _ENDINGS else words
        for tag, words in table.items()
    }
    hits = {tag: sum(counts[w] for w in words) for tag, words in table.items()}
    best = max(hits, key=lambda tag: hits[tag])
    if hits[best] < _MIN_SHARE * total or sum(1 for w in table[best] if counts[w]) < _MIN_DISTINCT:
        return ""
    for rival, words in table.items():
        if rival == best:
            continue
        own = [w for w in table[best] - words if counts[w]]
        ahead, behind = sum(counts[w] for w in own), sum(counts[w] for w in words - table[best])
        if ahead < max(2, (_OVER_ENGLISH if rival == "en" else _OVER_RIVAL) * behind):
            return ""
        if rival == "en" and len(own) < _MIN_DISTINCT:
            return ""
    return best


def detect(text: str) -> str:
    """Return the tag of the language ``text`` is surely written in, or empty when unsure."""
    prose = _NOT_PROSE.sub(" ", unicodedata.normalize("NFC", _sample(text)))
    letters: Counter[str] = Counter()
    for char, count in Counter(c for c in prose if c.isalpha()).items():
        letters[_script(char)] += count
    weighed = {s: n * _LETTER_WEIGHT.get(s, 1.0) for s, n in letters.items()}
    total = sum(weighed.values())
    if not total:
        return ""
    east_asian = sum(weighed.get(s, 0.0) for s in _EAST_ASIAN)
    if east_asian >= _MIN_SCRIPT_SHARE * total:
        kana = letters["HIRAGANA"] + letters["KATAKANA"]
        han = letters["CJK"]
        if kana + han < _MIN_SCRIPT_LETTERS // 2:
            return ""
        # Japanese prose is never without kana. A little of it in Chinese is a name or a quote.
        if letters["HIRAGANA"] >= 0.1 * (kana + han):
            return "ja"
        return "zh" if kana <= 0.02 * han and han >= _MIN_SCRIPT_LETTERS else ""
    script = max(weighed, key=lambda s: weighed[s])
    if not script or weighed[script] < _MIN_SCRIPT_SHARE * total:
        return ""
    if _SCRIPTS[script]:
        return _SCRIPTS[script] if weighed[script] >= _MIN_SCRIPT_LETTERS else ""
    return _by_words(_NAME.sub(" ", prose) if script == "LATIN" else prose, _WORDS[script])
