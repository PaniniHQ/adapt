#!/usr/bin/env python3
"""
One-off generator for the starter prompt banks (en-in.json, hi.json).

Run again after editing this file to regenerate the JSON prompt banks:
    python3 generate_prompts.py

This is NOT run by the server at request time -- it just produces the
static JSON files that the app reads from. Feel free to hand-edit the
JSON files afterwards; re-running this script will overwrite them.
"""
import json
from pathlib import Path

HERE = Path(__file__).parent

# ---------------------------------------------------------------------------
# English (en-in) -- hand-written conversational + news-style sentences,
# in an Indian-English register.
# ---------------------------------------------------------------------------

EN_CONVERSATIONAL = [
    "Hey, how was your day today?",
    "I just got back from the market, it was so crowded.",
    "Can you pick up some milk on your way home?",
    "I think we should leave a bit earlier tomorrow.",
    "The traffic on the highway was absolutely terrible this morning.",
    "Let's grab a cup of chai before the meeting starts.",
    "Did you watch the cricket match last night?",
    "My phone battery is almost dead, I need to charge it.",
    "I'm not sure if I locked the front door.",
    "The weather has been quite pleasant this week.",
    "Can you send me that file when you get a chance?",
    "I'll call you back in five minutes, I'm on another line.",
    "We should plan a trip to the hills this summer.",
    "Honestly, I didn't expect the movie to be that good.",
    "Is the Wi-Fi working for you? Mine keeps disconnecting.",
    "Let's order biryani tonight, I don't feel like cooking.",
    "I have a meeting at eleven, can we talk after that?",
    "The auto driver took a completely different route.",
    "Please don't forget to bring the umbrella, it might rain.",
    "I've been meaning to fix that leaking tap for weeks.",
    "Can you help me move this table to the other room?",
    "I just finished reading a really interesting book.",
    "Let's split the bill, it'll be easier that way.",
    "My cousin is visiting from Bangalore next weekend.",
    "The new cafe near my house has amazing filter coffee.",
    "I need to renew my driving licence this month.",
    "Could you please turn down the volume a little?",
    "We ran out of vegetables, I'll go grab some now.",
    "I'm trying to cut down on sugar these days.",
    "The kids have their exams starting from next Monday.",
    "I forgot my umbrella at the office again.",
    "Let's meet at the usual place around six.",
    "I couldn't sleep well because of the construction noise.",
    "Have you tried the new restaurant that opened downtown?",
    "I need to finish this report before the end of the day.",
    "The power went out for almost two hours yesterday.",
    "Can you recommend a good plumber in this area?",
    "I'm thinking of switching my broadband provider.",
    "We should catch up over the weekend, it's been a while.",
    "The lift in our building is under maintenance again.",
    "I left my charger at a friend's place last night.",
    "Let's not forget to water the plants before we leave.",
    "I really need a haircut, it's grown too long.",
    "The bus was late again, I almost missed my train.",
    "Can you double check the address before we head out?",
    "I've started going for a walk every morning.",
    "The internet speed here is a bit slow today.",
    "We need to buy groceries for the entire week.",
    "I'm learning to cook a few new recipes this month.",
    "Please remind me to pay the electricity bill.",
    "Can we reschedule our call to tomorrow afternoon?",
    "I think I left my keys inside the car.",
    "The parking near the mall is always full on weekends.",
    "Let's order some snacks for the movie tonight.",
    "I'm a bit worried about the deadline next week.",
    "Could you help me carry these bags upstairs?",
    "The neighbours are having a small get-together this evening.",
    "I need to get my laptop serviced, it's overheating.",
    "We should book the train tickets soon before prices go up.",
    "I just realised I forgot to reply to that email.",
]

EN_NEWS = [
    "The finance minister presented the annual budget in parliament today.",
    "Heavy rainfall has been predicted across several coastal districts this week.",
    "The stock market opened higher after a positive global trend.",
    "Authorities have announced new guidelines for road safety in the city.",
    "The state government launched a new scheme for small businesses.",
    "Scientists have discovered a new species of fish in the region.",
    "The cricket board confirmed the schedule for the upcoming series.",
    "A new metro line is expected to be operational by next year.",
    "The central bank kept interest rates unchanged this quarter.",
    "Farmers in the region are protesting against the new pricing policy.",
    "The health ministry issued an advisory ahead of the monsoon season.",
    "Traffic police have introduced stricter fines for signal jumping.",
    "The company reported a significant rise in quarterly profits.",
    "Local authorities are working to improve the water supply system.",
    "A major highway project was inaugurated by the chief minister.",
    "The university announced new admission dates for the coming session.",
    "Air quality levels in the capital worsened over the weekend.",
    "The airport authority introduced new security measures for passengers.",
    "Several schools announced a holiday due to the heavy rains.",
    "The technology sector saw major investments this year.",
    "A new startup policy was unveiled to support young entrepreneurs.",
    "The railway ministry announced additional trains for the festive season.",
    "Officials confirmed that the bridge repair work will begin next month.",
    "The court delivered its verdict on the long-pending case today.",
    "A cultural festival is being organised in the city this weekend.",
    "The power department announced scheduled maintenance in several areas.",
    "Researchers are studying the impact of climate change on local farming.",
    "The city corporation launched a cleanliness drive across all wards.",
    "A new hospital wing was inaugurated to increase bed capacity.",
    "The telecom regulator proposed new rules for internet pricing.",
]

EN_QUESTIONS = [
    "What time does the next train leave from the station?",
    "How far is the nearest hospital from here?",
    "Do you know if the shop is open on Sundays?",
    "Where did you keep the spare keys?",
    "What should I get for dinner tonight?",
    "How long will it take to reach the airport?",
    "Which route do you usually take to the office?",
    "Do you have any plans for the long weekend?",
    "What's the password for the office Wi-Fi?",
    "How much did the taxi cost from the airport?",
    "Can you tell me how this app works?",
    "What time should we meet tomorrow morning?",
    "Do you remember where we parked the car?",
    "How many people are joining us for dinner?",
    "What's the best way to get to the old city from here?",
]

EN_INSTRUCTIONS = [
    "Please turn left after the second signal and continue straight.",
    "Add two spoons of sugar and mix it well.",
    "Switch off the main power before you start the repair.",
    "Fill out the form and submit it at the front desk.",
    "Take the stairs on the right and go to the second floor.",
    "Keep the receipt safe in case you need a refund.",
    "Charge the device fully before using it for the first time.",
    "Press and hold the button for five seconds to reset it.",
    "Sign at the bottom of the page and hand it back to me.",
    "Boil the water first, then add the tea leaves.",
    "Close all the windows before you leave the house.",
    "Keep your identity card ready for verification at the gate.",
]

EN_CARRIER_NUMBERS = [
    "The meeting is scheduled for {time} on {day}.",
    "It usually takes about {number} minutes to reach {city} from here.",
    "There are {number} people waiting outside the office.",
    "The train to {city} departs at {time} sharp.",
    "We booked the tickets for {number} people this weekend.",
    "The flight to {city} got delayed by {number} minutes.",
    "I'll be free after {time}, let's talk then.",
    "The package should arrive within {number} days.",
    "They are opening a new branch in {city} next month.",
    "The parcel weighs about {number} kilograms.",
    "We have a family function in {city} next {day}.",
    "Call me around {time}, I should be free by then.",
]

EN_CITIES = ["Mumbai", "Delhi", "Bangalore", "Chennai", "Hyderabad", "Pune", "Kolkata", "Jaipur", "Ahmedabad", "Lucknow", "Kochi", "Chandigarh"]
EN_DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
EN_TIMES = ["nine in the morning", "half past ten", "noon", "two in the afternoon", "quarter to five", "seven in the evening", "eight thirty"]
EN_NUMBERS = ["two", "three", "five", "seven", "ten", "fifteen", "twenty", "thirty", "forty-five"]

# ---------------------------------------------------------------------------
# Hindi (hi) -- hand-written conversational + news-style sentences.
# ---------------------------------------------------------------------------

HI_CONVERSATIONAL = [
    "आज तुम्हारा दिन कैसा रहा?",
    "मैं अभी बाज़ार से लौटा हूँ, बहुत भीड़ थी।",
    "आते वक़्त थोड़ा दूध लेते आना।",
    "हमें कल थोड़ा जल्दी निकलना चाहिए।",
    "आज सुबह हाईवे पर बहुत ट्रैफिक था।",
    "मीटिंग शुरू होने से पहले चाय पी लेते हैं।",
    "क्या तुमने कल रात का मैच देखा?",
    "मेरे फ़ोन की बैटरी लगभग खत्म हो गई है।",
    "मुझे याद नहीं कि मैंने दरवाज़ा बंद किया या नहीं।",
    "इस हफ़्ते मौसम बहुत सुहावना रहा है।",
    "जब समय मिले तो वह फ़ाइल भेज देना।",
    "मैं पाँच मिनट में वापस कॉल करता हूँ।",
    "इस गर्मी में पहाड़ों पर घूमने चलते हैं।",
    "सच कहूँ तो फ़िल्म इतनी अच्छी नहीं थी जितनी सोची थी।",
    "क्या तुम्हारे यहाँ वाई-फ़ाई ठीक से चल रहा है?",
    "आज खाना बनाने का मन नहीं है, बिरयानी मँगवा लेते हैं।",
    "मेरी ग्यारह बजे मीटिंग है, उसके बाद बात करते हैं।",
    "ऑटो वाला बिल्कुल अलग रास्ते से ले गया।",
    "छाता ले लेना, बारिश हो सकती है।",
    "वह नल कई हफ़्तों से टपक रहा है, ठीक करवाना है।",
    "इस मेज़ को दूसरे कमरे में ले जाने में मदद करोगे?",
    "मैंने अभी एक बहुत दिलचस्प किताब खत्म की है।",
    "चलो बिल आधा-आधा बाँट लेते हैं।",
    "मेरा चचेरा भाई अगले हफ़्ते बैंगलोर से आ रहा है।",
    "घर के पास वाले नए कैफ़े की फ़िल्टर कॉफ़ी बहुत अच्छी है।",
    "इस महीने ड्राइविंग लाइसेंस रिन्यू करवाना है।",
    "आवाज़ थोड़ी कम कर दो प्लीज़।",
    "सब्ज़ी खत्म हो गई है, अभी लेकर आता हूँ।",
    "इन दिनों मैं चीनी कम करने की कोशिश कर रहा हूँ।",
    "बच्चों की परीक्षा अगले सोमवार से शुरू हो रही है।",
    "मैं फिर से ऑफ़िस में छाता भूल आया।",
    "शाम को छह बजे उसी जगह पर मिलते हैं।",
    "निर्माण कार्य के शोर की वजह से रात को नींद नहीं आई।",
    "क्या तुमने वह नया रेस्टोरेंट ट्राई किया जो अभी खुला है?",
    "आज दिन खत्म होने से पहले यह रिपोर्ट पूरी करनी है।",
    "कल लगभग दो घंटे बिजली नहीं आई।",
    "इस इलाके में कोई अच्छा प्लंबर बताओगे?",
    "मैं अपना ब्रॉडबैंड प्रोवाइडर बदलने की सोच रहा हूँ।",
    "बहुत दिन हो गए, इस वीकेंड मिलते हैं।",
    "हमारी बिल्डिंग की लिफ़्ट फिर से बंद है।",
    "मेरा चार्जर कल रात दोस्त के घर ही रह गया।",
    "जाने से पहले पौधों में पानी देना मत भूलना।",
    "बाल काफ़ी बढ़ गए हैं, कटवाने जाना है।",
    "बस फिर लेट हो गई, ट्रेन छूटते-छूटते बची।",
    "निकलने से पहले पता एक बार फिर से चेक कर लेना।",
    "मैंने हर सुबह टहलने जाना शुरू कर दिया है।",
    "आज यहाँ इंटरनेट थोड़ा धीमा चल रहा है।",
    "पूरे हफ़्ते का सामान लाना है।",
    "इस महीने मैं कुछ नई रेसिपी बनाना सीख रहा हूँ।",
    "बिजली का बिल भरना याद दिलाना।",
    "क्या हमारी कॉल कल दोपहर तक टाल सकते हैं?",
    "लगता है चाबी गाड़ी के अंदर ही रह गई।",
    "वीकेंड पर मॉल के पास पार्किंग हमेशा फुल रहती है।",
    "आज रात फ़िल्म के लिए कुछ स्नैक्स मँगवा लेते हैं।",
    "अगले हफ़्ते की डेडलाइन को लेकर थोड़ी चिंता है।",
    "ये बैग ऊपर ले जाने में मदद करोगे?",
    "आज शाम पड़ोसियों के यहाँ छोटी सी मिलन-सभा है।",
    "लैपटॉप गरम हो रहा है, सर्विस करवानी है।",
    "कीमतें बढ़ने से पहले ट्रेन की टिकट बुक कर लेते हैं।",
    "अभी याद आया कि मैंने उस ईमेल का जवाब नहीं दिया।",
]

HI_NEWS = [
    "वित्त मंत्री ने आज संसद में वार्षिक बजट पेश किया।",
    "इस सप्ताह कई तटीय ज़िलों में भारी बारिश की संभावना जताई गई है।",
    "वैश्विक रुझान सकारात्मक रहने से शेयर बाज़ार ऊँचाई पर खुला।",
    "प्रशासन ने शहर में सड़क सुरक्षा को लेकर नए दिशा-निर्देश जारी किए।",
    "राज्य सरकार ने छोटे व्यवसायों के लिए नई योजना शुरू की है।",
    "वैज्ञानिकों ने इस क्षेत्र में मछली की एक नई प्रजाति खोजी है।",
    "क्रिकेट बोर्ड ने आगामी सीरीज़ का कार्यक्रम तय कर दिया है।",
    "नई मेट्रो लाइन अगले साल तक शुरू होने की उम्मीद है।",
    "केंद्रीय बैंक ने इस तिमाही ब्याज दरों में कोई बदलाव नहीं किया।",
    "क्षेत्र के किसान नई मूल्य नीति के खिलाफ़ प्रदर्शन कर रहे हैं।",
    "स्वास्थ्य मंत्रालय ने मानसून से पहले एक एडवाइज़री जारी की है।",
    "ट्रैफ़िक पुलिस ने सिग्नल तोड़ने पर सख़्त जुर्माने की व्यवस्था लागू की है।",
    "कंपनी ने इस तिमाही मुनाफ़े में अच्छी बढ़ोतरी दर्ज की है।",
    "स्थानीय प्रशासन जल आपूर्ति व्यवस्था सुधारने पर काम कर रहा है।",
    "मुख्यमंत्री ने एक बड़े हाईवे प्रोजेक्ट का उद्घाटन किया।",
    "विश्वविद्यालय ने आगामी सत्र के लिए नई प्रवेश तिथियाँ घोषित कीं।",
    "इस वीकेंड राजधानी में हवा की गुणवत्ता और खराब हो गई।",
    "हवाई अड्डा प्रशासन ने यात्रियों के लिए नए सुरक्षा उपाय लागू किए हैं।",
    "भारी बारिश के चलते कई स्कूलों में छुट्टी की घोषणा की गई।",
    "इस साल तकनीकी क्षेत्र में बड़ा निवेश देखने को मिला।",
    "युवा उद्यमियों के समर्थन के लिए नई स्टार्टअप नीति पेश की गई।",
    "रेल मंत्रालय ने त्योहारी सीज़न के लिए अतिरिक्त ट्रेनें घोषित कीं।",
    "अधिकारियों ने बताया कि पुल की मरम्मत का काम अगले महीने शुरू होगा।",
    "अदालत ने लंबे समय से लंबित मामले में आज अपना फ़ैसला सुनाया।",
    "इस वीकेंड शहर में एक सांस्कृतिक उत्सव का आयोजन किया जा रहा है।",
    "बिजली विभाग ने कई इलाकों में निर्धारित रखरखाव की घोषणा की।",
    "शोधकर्ता स्थानीय खेती पर जलवायु परिवर्तन के असर का अध्ययन कर रहे हैं।",
    "नगर निगम ने सभी वार्डों में सफ़ाई अभियान शुरू किया।",
    "बेड क्षमता बढ़ाने के लिए एक नए अस्पताल विंग का उद्घाटन हुआ।",
    "दूरसंचार नियामक ने इंटरनेट मूल्य निर्धारण के लिए नए नियम प्रस्तावित किए।",
]

HI_QUESTIONS = [
    "स्टेशन से अगली ट्रेन कितने बजे जाएगी?",
    "यहाँ से सबसे नज़दीकी अस्पताल कितनी दूर है?",
    "क्या पता है दुकान रविवार को खुली रहती है या नहीं?",
    "स्पेयर चाबी कहाँ रखी थी?",
    "आज रात खाने में क्या बनाएँ?",
    "एयरपोर्ट पहुँचने में कितना समय लगेगा?",
    "तुम आमतौर पर ऑफ़िस के लिए कौन सा रास्ता लेते हो?",
    "लंबे वीकेंड के लिए कोई प्लान है क्या?",
    "ऑफ़िस के वाई-फ़ाई का पासवर्ड क्या है?",
    "एयरपोर्ट से टैक्सी का किराया कितना लगा?",
    "मुझे बताओगे यह ऐप कैसे काम करता है?",
    "कल सुबह हम कितने बजे मिलें?",
    "याद है हमने गाड़ी कहाँ पार्क की थी?",
    "डिनर के लिए कितने लोग आ रहे हैं?",
    "यहाँ से पुराने शहर जाने का सबसे अच्छा रास्ता क्या है?",
]

HI_INSTRUCTIONS = [
    "दूसरे सिग्नल के बाद बाएँ मुड़ें और सीधे चलते रहें।",
    "दो चम्मच चीनी डालें और अच्छे से मिला लें।",
    "मरम्मत शुरू करने से पहले मेन पावर बंद कर दें।",
    "फ़ॉर्म भरकर रिसेप्शन पर जमा कर दें।",
    "दाईं तरफ़ की सीढ़ियों से दूसरी मंज़िल पर जाएँ।",
    "रसीद संभालकर रखें, अगर रिफ़ंड चाहिए तो काम आएगी।",
    "पहली बार इस्तेमाल करने से पहले डिवाइस को पूरा चार्ज कर लें।",
    "रीसेट करने के लिए बटन को पाँच सेकंड तक दबाकर रखें।",
    "पन्ने के नीचे साइन करके मुझे वापस दे दें।",
    "पहले पानी उबालें, फिर चायपत्ती डालें।",
    "घर से निकलने से पहले सभी खिड़कियाँ बंद कर लें।",
    "गेट पर वेरिफ़िकेशन के लिए अपना पहचान पत्र तैयार रखें।",
]

HI_CARRIER_NUMBERS = [
    "मीटिंग {day} को {time} बजे रखी गई है।",
    "यहाँ से {city} पहुँचने में लगभग {number} मिनट लगते हैं।",
    "ऑफ़िस के बाहर {number} लोग इंतज़ार कर रहे हैं।",
    "{city} जाने वाली ट्रेन ठीक {time} बजे निकलती है।",
    "हमने इस वीकेंड के लिए {number} लोगों की टिकट बुक की है।",
    "{city} की फ़्लाइट {number} मिनट लेट हो गई।",
    "मैं {time} बजे के बाद फ़्री रहूँगा, तब बात करते हैं।",
    "पार्सल {number} दिनों में पहुँच जाना चाहिए।",
    "वे अगले महीने {city} में नई शाखा खोल रहे हैं।",
    "पार्सल का वज़न लगभग {number} किलो है।",
    "अगले {day} हमारे यहाँ {city} में एक पारिवारिक कार्यक्रम है।",
    "मुझे {time} बजे के आसपास कॉल करना, मैं फ़्री रहूँगा।",
]

HI_CITIES = ["मुंबई", "दिल्ली", "बैंगलोर", "चेन्नई", "हैदराबाद", "पुणे", "कोलकाता", "जयपुर", "अहमदाबाद", "लखनऊ", "कोच्चि", "चंडीगढ़"]
HI_DAYS = ["सोमवार", "मंगलवार", "बुधवार", "गुरुवार", "शुक्रवार", "शनिवार", "रविवार"]
HI_TIMES = ["सुबह नौ", "साढ़े दस", "दोपहर बारह", "दोपहर दो", "पौने पाँच", "शाम सात", "साढ़े आठ"]
HI_NUMBERS = ["दो", "तीन", "पाँच", "सात", "दस", "पंद्रह", "बीस", "तीस", "पैंतालीस"]


def expand_carriers(carriers, cities, days, times, numbers):
    out = []
    for i, tmpl in enumerate(carriers):
        city = cities[i % len(cities)]
        day = days[i % len(days)]
        time = times[i % len(times)]
        number = numbers[i % len(numbers)]
        out.append(tmpl.format(city=city, day=day, time=time, number=number))
        # a second variant with a different substitution to double up variety
        city2 = cities[(i + 5) % len(cities)]
        day2 = days[(i + 3) % len(days)]
        time2 = times[(i + 2) % len(times)]
        number2 = numbers[(i + 4) % len(numbers)]
        out.append(tmpl.format(city=city2, day=day2, time=time2, number=number2))
    return out


def build(lang_code, conversational, news, questions, instructions, carriers, cities, days, times, numbers):
    items = []
    idx = 0

    def add(text, category):
        nonlocal idx
        idx += 1
        items.append({"id": f"{lang_code}-{idx:04d}", "text": text, "category": category})

    for t in conversational:
        add(t, "conversational")
    for t in news:
        add(t, "news")
    for t in questions:
        add(t, "question")
    for t in instructions:
        add(t, "instruction")
    for t in expand_carriers(carriers, cities, days, times, numbers):
        add(t, "conversational")

    return items


def main():
    en = build("en-in", EN_CONVERSATIONAL, EN_NEWS, EN_QUESTIONS, EN_INSTRUCTIONS,
                EN_CARRIER_NUMBERS, EN_CITIES, EN_DAYS, EN_TIMES, EN_NUMBERS)
    hi = build("hi", HI_CONVERSATIONAL, HI_NEWS, HI_QUESTIONS, HI_INSTRUCTIONS,
                HI_CARRIER_NUMBERS, HI_CITIES, HI_DAYS, HI_TIMES, HI_NUMBERS)

    (HERE / "en-in.json").write_text(json.dumps(en, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (HERE / "hi.json").write_text(json.dumps(hi, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"en-in.json: {len(en)} prompts")
    print(f"hi.json:    {len(hi)} prompts")


if __name__ == "__main__":
    main()
