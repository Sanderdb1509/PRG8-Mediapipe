# Theorie Trainer

Een hulptool voor rij-instructeurs waarmee leerlingen kunnen oefenen met verkeerssituaties door middel van handgebaren. De app herkent handgebaren via de webcam en koppelt deze aan stoplicht-acties.

## Draait live op www.sanderdenbutter.nl

## Installatie

Zorg dat je Node.js hebt geïnstalleerd (versie 20.19+ of 22.12+).

```bash
npm install
npm run dev
```

De app draait op http://localhost:3000

## Hoe werkt het?

De app gebruikt je webcam om handgebaren te herkennen. Je traint eerst het model met drie gebaren:

| Gebaar | Betekenis |
|--------|-----------|
| Open hand (✋) | STOP - rood licht |
| Peace teken (✌️) | HAASTEN - oranje licht |
| Duim omhoog (👍) | RIJDEN - groen licht |

## Theorie Trainer

Hier train je het model:

1. Klik op de sleutel om de camera te starten
2. Kies welk gebaar je wilt trainen (stop, haasten of rijden)
3. Maak het gebaar voor de camera en klik "Opslaan"
4. Herhaal dit minimaal 20 keer per gebaar
5. Varieer een beetje met je handpositie, dat verbetert de herkenning

Als je genoeg samples hebt verzameld, kun je naar de test-tab om te kijken hoe goed je model werkt. Streef naar 80% of hoger.

Je kunt je training data exporteren als JSON bestand om later weer te gebruiken.

## Praktijk Simulator

Klik op "Naar Praktijk" om verkeerssituaties te oefenen. Hier krijg je plaatjes van verkeerssituaties te zien en moet je met het juiste handgebaar aangeven wat je zou doen.

Je moet eerst je getrainde JSON bestand importeren voordat je kunt beginnen.

## Technologie

- React + Vite
- MediaPipe voor hand tracking
- KNN (K-Nearest Neighbors) voor classificatie

## Tips

- Zorg voor goede belichting
- Houd je hand stabiel bij het opslaan
- Train met verschillende handposities voor betere resultaten
