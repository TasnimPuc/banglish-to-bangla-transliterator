# Banglish → Bangla transliterator — results

Character-level Transformer (16.8 M parameters, d=384, 4+4 layers, 6 heads) trained on every labelled BanglaTLit sentence
and every Aksharantar Bengali word pair. Best checkpoint: step 28,416 of 28,416.
Deployment mode chosen on validation: **sentence-level** decoding. Device: cuda · runtime 23.4 min.

## Data
| kind   | split   |   pairs |   mean_src_chars |
|:-------|:--------|--------:|-----------------:|
| sent   | test    |    2499 |             56.9 |
| sent   | train   |   38424 |             56.4 |
| sent   | val     |    1500 |             56.4 |
| word   | test    |   14166 |              8.3 |
| word   | train   | 1231428 |              9.3 |
| word   | val     |   11276 |              8.2 |

## Test results (lower CER / WER is better)
- **BanglaTLit test**: real romanized Bangla from social media, sentence level (the target task).
- **Aksharantar test**: single words in standard romanization.
- *Avro Phonetic* = the rule-based keyboard layout; *word-by-word* = our model on each word separately (no sentence
  context); *beam* = beam search with 4 beams.

| test                   | system                          |   cer |   wer |   exact |
|:-----------------------|:--------------------------------|------:|------:|--------:|
| BanglaTLit (sentences) | Avro Phonetic (rules)           | 0.289 | 0.687 |   0.006 |
| Aksharantar (words)    | Avro Phonetic (rules)           | 0.350 | 0.880 |   0.120 |
| BanglaTLit (sentences) | Char-Transformer (greedy)       | 0.207 | 0.463 |   0.106 |
| BanglaTLit (sentences) | Char-Transformer (beam 4)       | 0.195 | 0.442 |   0.111 |
| BanglaTLit (sentences) | Char-Transformer (word-by-word) | 0.215 | 0.569 |   0.024 |
| Aksharantar (words)    | Char-Transformer (greedy)       | 0.179 | 0.615 |   0.385 |
| Aksharantar (words)    | Char-Transformer (beam 4)       | 0.176 | 0.606 |   0.394 |

![length](figures/cer_by_length.png)
![history](figures/training.png)

## Examples (BanglaTLit test)
| Banglish                                                                       | Avro                                                                 | ours                                                                   | reference                                                                |
|:-------------------------------------------------------------------------------|:---------------------------------------------------------------------|:-----------------------------------------------------------------------|:-------------------------------------------------------------------------|
| tahole share korun?                                                            | তাহলে শেয়ার করুন?                                                     | তাহলে শেয়ার করুন?                                                       | তাহলে শেয়ার করুন?                                                         |
| kivabe kaj korbo likhennai to                                                  | কিভাবে কাজ করব লিখেন্নাই ত                                             | কিভাবে কাজ করবো লিখেননাই তো                                            | কিভাবে কাজ করবো লিখেন নাই তো                                             |
| ami desime korte pari na smake kew desine kore diben. ☺???????????⛄???        | আমি দেসিমে করতে পারি না স্মাকে কেও দেসিনে করে দিবেন। ☺???????????⛄??? | আমি দেশিমে করতে পারি না স্মাকে কেউ দেশিনে করে দিবেন .????????????????    | আমি দেশী মেয়ে করতে পারি না স্মোক কেউ ডিজাইন করে দিবেন 🙂????????☃️??       |
| ami 1.5gb nilam                                                                | আমি ১।৫গব নিলাম                                                      | আমি ৫.১জিবি নিলাম                                                      | আমি ১.৫ জিবি নিলাম                                                       |
| copy post tricknow24.com                                                       | চপ্য পস্ত ত্রিচকনও২৪।চম                                                  | কপি পোস্ট ট্রিকনাও.কম                                                     | কপি পোস্ট Tricknow24.Com                                                  |
| accha vai kono new server er 80 bade onno port open thakle er por ki krte hbe? | আচ্ছা ভাই কন নেও সার্ভার এর ৮০ বাদে অন্ন পরত অপেন থাক্লে এর পর কি ক্রতে হবে? | আচ্ছা ভাই কোনো নিউ সার্ভার ৮০ বাদে অন্য পোর্ট ওপেন থাকলে এর পর কি করতে হবে?  | আচ্ছা ভাই কোনো নিউ সার্ভার এর ৮০ বাদে অন্য পোর্ট ওপেন থাকলে এর পর কি করতে হবে? |
| ei post ami 1mas agei korsi but ekhono pending ache                            | এই পস্ত আমি ১মাস আগেই করসি বুত এখন পেন্দিং আছে                            | এই পোস্ট আমি ১মাস আগেই করসি বাট এখনো পেন্ডিং আছে                           | এই পোস্ট আমি ১মাস আগেই করসি বাট এখনো পেন্ডিং আছে                             |
| daki ki hoy…r hoyla tnx                                                        | দাকি কি হয়…র হয়লা ত্নক্স                                               | দেখি কি হয় …আর হইলে থ্যাংকস                                               | দেখি কি হয় …আর হইলে থ্যাংক্স                                                 |
| r sabit vaia.. apnr kase ki youtube video downloader script ta hbe?? ??        | র সাবিত ভাইয়া।। আপ্ন্র কাসে কি ইউটিউব ভিডিও ডাউনলোডএর সচ্রিপ্ত তা হবে?? ?? | আর সাবিট ভাইয়া.. আপনার কাছে কি ইউটিউব ভিডিও ডাউনলোডার স্ক্রিপ্ট টা হবে????? | আর ইউসার ভাইয়া .. আপনার কাসে কি ইউটিউব ভিডিও ডাউনলোডার স্ক্রিপ্ট টা হবে ?? ?? |
| sry asole opera mini,uc diya hoccilo na tai phn er browser diya hoice          | স্র্য আসলে অপেরা মিনি,উচ দিয়া হচ্চিল না তাই ফন এর ব্রওসের দিয়া হইচে        | সরি আসলে ওপেরা মিনি ,ইউসি দিয়ে হচ্ছিল না তাই ফোন এর ব্রাউজার দিয়ে হইসে     | সরি আসলে অপেরা মিনি ,ইউসি দিয়ে হচ্ছিলো না তাই ফোন এর ব্রাউসার দিয়ে হইসে      |
| 1 ghonta mic chara khelle 20mb…..mic soho mane kotha bole khelle 50mb          | ১ ঘন্তা মিচ ছারা খেল্লে ২০ম্ব…।।মিচ সহ মানে কথা বলে খেল্লে ৫০ম্ব             | ১ ঘন্টা মাইস ছাড়া খেললে ২০এমবি..মাইক সহ মানে কথা বলে খেলললে ৫০এমবি       | ১ ঘন্টা মাইক ছাড়া খেললে ২০এমবি …..মাইক সহ মানে কথা বলে খেললে ৫০এমবি        |
| vai amr account verify kora. kintu amr jonno avileable dekhasse na.            | ভাই আম্র অ্যাকাউন্ট ভেরিফ্য করা। কিন্তু আম্র জন্ন আভিলেয়াব্লে দেখাসসে না।       | ভাই আমার একাউন্ট ভেরিফাই করা। কিন্তু আমার জন্য এভিলিবল দেখাচ্ছে না।          | ভাই আমার একাউন্ট ভেরিফাই করা . কিন্তু আমার জন্য এভাইলেবেল দেখাচ্ছে না .        |

## Notes
- Inputs are lower-cased and Unicode-normalised (NFC). Avro is case-sensitive and gets the lower-cased text, as people
  type Banglish.
- Training pairs that also occur in val / test were removed before training.
