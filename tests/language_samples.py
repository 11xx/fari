"""Texts written for these tests: ``(language, text)``, short and long."""

FOREIGN = [
    ("pt", "Bom dia, como você está hoje? Não esqueça de trazer os livros para a aula."),
    ("pt", "O barco saiu do porto ao amanhecer, quando a neblina ainda cobria a baía. Ninguém falava. "
           "O capitão olhava para o mapa e, de vez em quando, dizia que faltava pouco para chegar à ilha."),
    ("pt", "Para instalar o programa, abra o terminal e execute o comando indicado na página. "
           "Se o download falhar, verifique a conexão e tente de novo mais tarde."),
    ("pt", "Voce nao precisa ter pressa, porque ainda temos muito tempo ate a chegada do trem."),
    ("pt", "O João comprou um laptop novo na Best Buy, mas o Windows não funciona com o software que ele usa no trabalho."),
    ("es", "No sé dónde están las llaves, pero creo que las dejé en la mesa de la cocina."),
    ("es", "La biblioteca abre a las nueve. Los niños llegan primero, porque les gusta sentarse junto a la "
           "ventana, y después vienen los mayores con sus periódicos y su café."),
    ("es", "El equipo publicó una nueva versión del software con soporte para Linux y corrigió varios errores de la interfaz."),
    ("fr", "Je ne sais pas si le train est déjà parti, mais nous pouvons encore essayer."),
    ("fr", "L’eau montait lentement dans la rue. Les voisins avaient sorti les meubles, et l’on entendait "
           "au loin la cloche de l’église qui sonnait pour prévenir les gens du village."),
    ("fr", "Cette mise à jour corrige un problème d'affichage dans le navigateur et améliore les performances de l'application."),
    ("it", "Non so perché il treno sia in ritardo, ma possiamo aspettare qui con gli altri."),
    ("it", "La nonna preparava il pane ogni sabato. Noi bambini stavamo seduti intorno al tavolo e "
           "aspettavamo che la cucina si riempisse di quel profumo che non ho più sentito."),
    ("de", "Ich weiß nicht, ob der Zug schon abgefahren ist, aber wir können es noch versuchen."),
    ("de", "Der Regen hatte die ganze Nacht nicht aufgehört. Am Morgen stand das Wasser im Keller, und "
           "die Nachbarn trugen ihre Kisten auf die Straße."),
    ("nl", "Ik weet niet of de trein al weg is, maar we kunnen het nog steeds proberen."),
    ("sv", "Jag vet inte om tåget redan har gått, men vi kan fortfarande försöka hinna med det."),
    ("da", "Hun sagde, at toget var kørt for en time siden, og at vi ikke skulle vente. Hvis du vil, kan vi "
           "tage bussen af sted i morgen, og så bliver det hele meget nemmere, hvad der end sker."),
    ("nb", "Hun sa at toget hadde gått for en time siden, og at vi ikke burde vente. Hva med å ta bussen i "
           "morgen etter frokost? Noen av oss har bare noe å gjøre først, men det blir ikke mye."),
    ("fi", "En tiedä, onko juna jo lähtenyt, mutta voimme vielä yrittää, jos olet valmis nyt."),
    ("pl", "Nie wiem, czy pociąg już odjechał, ale możemy jeszcze spróbować, bo to nie jest daleko."),
    ("cs", "Nevím, jestli vlak už odjel, ale můžeme to ještě zkusit, protože to není daleko a je brzy."),
    ("ro", "Nu știu dacă trenul a plecat deja, dar putem să încercăm, pentru că nu este departe de aici."),
    ("hu", "Nem tudom, hogy a vonat elment-e már, de még megpróbálhatjuk, mert ez nem olyan messze van."),
    ("tr", "Tren gitti mi bilmiyorum ama yine de deneyebiliriz, çünkü istasyon çok uzak değil ve daha erken."),
    ("id", "Saya tidak tahu apakah kereta itu sudah berangkat, tetapi kita masih bisa mencoba untuk pergi."),
    ("vi", "Tôi không biết tàu đã đi chưa, nhưng chúng ta vẫn có thể thử vì nhà ga không xa."),
    ("ca", "No sé si el tren ja ha sortit, però encara ho podem provar perquè l'estació no és lluny del poble, i "
           "també hi ha un autobús que surt més tard amb els altres."),
    ("ru", "Я не знаю, ушёл ли поезд, но мы ещё можем попробовать, потому что это не так далеко."),
    ("uk", "Я не знаю, чи поїзд уже пішов, але ми ще можемо спробувати, тому що це не так далеко."),
    ("el", "Δεν ξέρω αν το τρένο έφυγε, αλλά μπορούμε ακόμα να προσπαθήσουμε."),
    ("ja", "電車がもう出たかどうか分かりませんが、まだ間に合うかもしれません。"),
    ("ja", "このAPIはJSONを返しますので、結果を画面に表示する前に必ず内容を確認してください。"),
    ("zh", "我不知道火车是不是已经开走了，但是我们还可以试一试，因为车站离这里不远。"),
    ("ko", "기차가 이미 떠났는지 모르겠지만 아직 시도해 볼 수 있습니다."),
    ("hi", "मुझे नहीं पता कि ट्रेन चली गई है या नहीं, लेकिन हम अभी भी कोशिश कर सकते हैं।"),
    ("ar", "لا أعرف إن كان القطار قد غادر، لكن يمكننا أن نحاول لأن المحطة ليست بعيدة عن هذا المكان."),
    ("he", "אני לא יודע אם הרכבת כבר יצאה, אבל אנחנו עדיין יכולים לנסות."),
    ("th", "ฉันไม่รู้ว่ารถไฟออกไปแล้วหรือยัง แต่เรายังลองได้"),
]

# English, or not enough of anything else to be sure.
NOT_FOREIGN = [
    "We walked from Plaza de la Constitución to Calle de los Olmos and then to Casa de las Flores.",
    "Rio de Janeiro, São Paulo and Belo Horizonte are the largest cities in the region.",
    "She laughed and said, “No me digas que no lo sabes, mi amor”, and then she left without the keys.",
    "The motto “liberté, égalité, fraternité” is carved over the door of every town hall in France.",
    "Ludwig van Beethoven, Johann Wolfgang von Goethe and Alexander von Humboldt never met there.",
    "Le Monde, Der Spiegel, El País and La Repubblica all ran the story on the front page.",
    "He ordered the pasta alla norma, the insalata di mare and a glass of vino della casa.",
    "Her favourite film is La vita è bella; his is El laberinto del fauno, or maybe Das Leben der Anderen.",
    "The word 電車 means train, and 駅 means station.",
    "In Russian, спасибо means thank you.",
    "“C’est la vie”, he said. “Que sera, sera”, she replied, and neither of them smiled.",
    "The die was cast in an iron mould, and the men who made it were as proud as he was.",
    "pip install fari && fari speak -i chapter.txt --route local:kokoro",
    "La casa de papel",
    "Bom dia!",
    "Pão de queijo, R$ 5,00",
    "Obrigado",
    "Привет!",
    "東京",
    "",
    "1234 5678 90",
    "https://example.com/de/la/que/el/en/los",
    "The Portuguese text reads as follows, and the class translates it together. “O barco saiu do porto ao "
    "amanhecer.” What does it say about the hour, and which word tells you that the boat was leaving?",
]
