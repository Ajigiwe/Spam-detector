# Define templates components for generating synthetic modern spam sentences
subjects = ["This site", "This app", "Crypto", "Bitcoin", "The link", "My profile"]
verbs = ["is legit", "is guaranteed", "will make you rich", "has free iphones", "is giving away money"]
actions = ["check it out now!!", "click here!", "sign up fast", "don't miss out", "claim your prize"]

# Generate permutations of templates to form modern slang spam samples
modern_spam = set()
for s in subjects:
    for v in verbs:
        for a in actions:
            modern_spam.update([
                f"{s} {v}, {a}",
                f"Wow {s.lower()} {v} {a}",
                f"{s} {v} {a}!!!"
            ])

# Add specific adversarial edge cases manually
modern_spam.update([
    "This site is legit, check it out now!!",
    "Wow this site is legit , i just won a new iphone",
    "Check out this legit site now!!"
])

# Append the generated spam examples to dataset/spam.csv in TSV format
with open('dataset/spam.csv', 'a', encoding='utf-8') as f:
    f.writelines(f"spam\t{msg}\n" for msg in modern_spam)

print(f"Appended {len(modern_spam)} modern spam examples to dataset.")
