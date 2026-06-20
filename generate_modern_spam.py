import itertools
import random

subjects = ["This site", "This app", "Crypto", "Bitcoin", "The link", "My profile"]
verbs = ["is legit", "is guaranteed", "will make you rich", "has free iphones", "is giving away money"]
actions = ["check it out now!!", "click here!", "sign up fast", "don't miss out", "claim your prize"]

modern_spam = []
for s in subjects:
    for v in verbs:
        for a in actions:
            modern_spam.append(f"{s} {v}, {a}")
            modern_spam.append(f"Wow {s.lower()} {v} {a}")
            modern_spam.append(f"{s} {v} {a}!!!")

# also some direct adversarial ones
modern_spam.append("This site is legit, check it out now!!")
modern_spam.append("Wow this site is legit , i just won a new iphone")
modern_spam.append("Check out this legit site now!!")

# append to dataset
with open('dataset/spam.csv', 'a', encoding='utf-8') as f:
    for msg in set(modern_spam):
        f.write(f"spam\t{msg}\n")

print(f"Appended {len(set(modern_spam))} modern spam examples to the dataset!")
