from spam_detector_ai.prediction.predict import VotingSpamDetector

detector = VotingSpamDetector()

msg = "Hi, I'd like a quote for a website redesign."
result = detector.score(msg).as_dict()

print("score:", round(result["score"], 3), "-> spam" if result["is_spam"] else "-> ham")
for v in result["votes"]:
    print(f'{v["classifier"]:22} {"SPAM" if v["vote"] else "ham"}')
