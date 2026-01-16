from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

print("Merhana.Ben ChatTRC.Ben duygularınızı algılarım")

Cümleler =[
    "LGS'den 300 alıp güzel bir liseye gittim.",
    "Marhebe",
    "Allah'ım şükürler olsun!",
    "Zatüre olduğum için 5 gün hastanede yatmam gerekmiş",
    "Kötü bir işe gidiyor",
    "Karanlıkta bir şey bana bakıyor",
    "İyimser birisi",
    "Medeniyetler tıp 0'dan 6'ya kadar çıkabilir",
    "Öylece bana dimdik bakıyor",
    "Ona zorbalık yapıyorlar"
]

Etiketler = [
    0,
    4,
    0,
    1,
    1,
    2,
    0,
    3,
    2,
    1,
]

Dönüştürücü = CountVectorizer()
X = Dönüştürücü.fit_transform(Cümleler)

zeka = MultinomialNB()
zeka.fit(X, Etiketler)

print("ChatTRC kesinlikle öğrendi!\n")

Mesaj = input("Bir mesaj yazarmısınız?")

Mesaj_sayı = Dönüştürücü.transform([Mesaj])
sonuç = zeka.predict(Mesaj_sayı)

if sonuç[0] == 0:
  print("Bu mesaj güzel")
elif sonuç[0] == 1:
  print("Bu mesaj kötü")
elif sonuç[0] == 2:
  print("Bu mesaj korkutucu")
elif sonuç[0] == 3:
  print("Bu mesaj bilgilendirici")
else:
  print("Bu mesaj tanımsız")
  print("Bilinmeyen kategori")
