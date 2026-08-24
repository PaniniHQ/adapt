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

# ---------------------------------------------------------------------------
# Tamil (ta) -- hand-written conversational + news-style sentences.
# ---------------------------------------------------------------------------

TA_CONVERSATIONAL = [
    "இன்று உன் நாள் எப்படி இருந்தது?",
    "நான் இப்போதுதான் சந்தையிலிருந்து திரும்பி வந்தேன், நிறைய கூட்டமாக இருந்தது.",
    "வரும்போது கொஞ்சம் பால் வாங்கி வா.",
    "நாளை நாம் கொஞ்சம் சீக்கிரம் கிளம்ப வேண்டும்.",
    "இன்று காலை நெடுஞ்சாலையில் நிறைய போக்குவரத்து நெரிசல் இருந்தது.",
    "மீட்டிங் தொடங்குவதற்கு முன் ஒரு கப் தேநீர் குடிப்போம்.",
    "நேற்று இரவு மேட்ச் பார்த்தாயா?",
    "என் போன் பேட்டரி கிட்டத்தட்ட காலியாகிவிட்டது.",
    "கதவை பூட்டினேனா என்று எனக்கு நினைவில்லை.",
    "இந்த வாரம் வானிலை மிகவும் இதமாக இருந்தது.",
    "நேரம் கிடைக்கும்போது அந்த கோப்பை அனுப்பி வை.",
    "நான் ஐந்து நிமிடத்தில் திரும்ப அழைக்கிறேன்.",
    "இந்த கோடையில் மலைப்பகுதிக்கு பயணம் போகலாம்.",
    "உண்மையைச் சொன்னால், படம் அவ்வளவு நன்றாக இல்லை.",
    "உன் வீட்டில் வைஃபை சரியாக வேலை செய்கிறதா?",
    "இன்று சமைக்க மனசில்லை, பிரியாணி ஆர்டர் செய்வோம்.",
    "எனக்கு பதினொரு மணிக்கு மீட்டிங் இருக்கு, அதற்குப் பின் பேசலாம்.",
    "ஆட்டோக்காரர் முற்றிலும் வேறு வழியில் அழைத்துச் சென்றார்.",
    "குடை எடுத்துக்கொள், மழை வரலாம்.",
    "அந்த குழாய் பல வாரங்களாக ஒழுகுகிறது, சரிசெய்ய வேண்டும்.",
    "இந்த மேஜையை மறு அறைக்கு நகர்த்த உதவுவாயா?",
    "நான் இப்போதுதான் ஒரு சுவாரஸ்யமான புத்தகத்தை முடித்தேன்.",
    "பில்லை பாதி பாதியாக பிரித்துக்கொள்வோம்.",
    "என் சித்தப்பா பையன் அடுத்த வாரம் பெங்களூருவிலிருந்து வருகிறார்.",
    "வீட்டுக்கு அருகில் உள்ள புதிய கஃபேயின் ஃபில்டர் காபி மிகவும் நன்றாக இருக்கிறது.",
    "இந்த மாதம் ஓட்டுநர் உரிமத்தை புதுப்பிக்க வேண்டும்.",
    "தயவுசெய்து சத்தத்தை கொஞ்சம் குறை.",
    "காய்கறி தீர்ந்துவிட்டது, இப்போதே வாங்கி வருகிறேன்.",
    "இந்த நாட்களில் சர்க்கரையைக் குறைக்க முயற்சிக்கிறேன்.",
    "பிள்ளைகளுக்கு அடுத்த திங்கள்கிழமை முதல் தேர்வு தொடங்குகிறது.",
    "மீண்டும் ஆபிஸில் குடையை மறந்துவிட்டேன்.",
    "மாலை ஆறு மணிக்கு அதே இடத்தில் சந்திப்போம்.",
    "கட்டுமான சத்தத்தால் இரவில் தூக்கம் வரவில்லை.",
    "புதிதாக திறந்த அந்த ரெஸ்டாரண்ட்டை முயற்சி செய்தாயா?",
    "இன்று நாள் முடிவதற்குள் இந்த ரிப்போர்ட்டை முடிக்க வேண்டும்.",
    "நேற்று கிட்டத்தட்ட இரண்டு மணி நேரம் மின்சாரம் இல்லை.",
    "இந்த பகுதியில் நல்ல பிளம்பரை பரிந்துரைக்க முடியுமா?",
    "நான் என் ப்ராட்பேண்ட் நிறுவனத்தை மாற்ற யோசிக்கிறேன்.",
    "நிறைய நாள் ஆகிவிட்டது, இந்த வார இறுதியில் சந்திப்போம்.",
    "நம் கட்டிடத்தின் லிஃப்ட் மீண்டும் பழுதாகிவிட்டது.",
    "என் சார்ஜர் நேற்று இரவு நண்பன் வீட்டிலேயே இருந்துவிட்டது.",
    "கிளம்புவதற்கு முன் செடிகளுக்கு தண்ணீர் ஊற்ற மறக்காதே.",
    "முடி நிறைய வளர்ந்துவிட்டது, வெட்ட வேண்டும்.",
    "பஸ் மீண்டும் தாமதமானது, ரயிலைத் தவறவிடும் அளவுக்கு.",
    "கிளம்புவதற்கு முன் முகவரியை மீண்டும் ஒரு முறை சரிபார்.",
    "நான் தினமும் காலையில் நடைப்பயிற்சி செல்ல ஆரம்பித்திருக்கிறேன்.",
    "இன்று இங்கே இண்டர்நெட் வேகம் கொஞ்சம் மெதுவாக இருக்கிறது.",
    "இந்த வாரம் முழுவதற்குமான மளிகைப் பொருட்களை வாங்க வேண்டும்.",
    "இந்த மாதம் சில புதிய சமையல் குறிப்புகளை கற்றுக்கொள்கிறேன்.",
    "மின்சார பில் கட்ட நினைவூட்டு.",
    "நம் கால் நாளை மதியத்திற்கு தள்ளி வைக்க முடியுமா?",
    "சாவி காரிலேயே இருக்கிறது போல தோன்றுகிறது.",
    "வார இறுதியில் மாலின் அருகே பார்க்கிங் எப்போதும் நிறைந்திருக்கும்.",
    "இன்று இரவு படத்திற்கு கொஞ்சம் ஸ்நாக்ஸ் ஆர்டர் செய்வோம்.",
    "அடுத்த வார டெட்லைன் பற்றி கொஞ்சம் கவலையாக இருக்கிறது.",
    "இந்த பைகளை மேலே எடுத்துச் செல்ல உதவுவாயா?",
    "இன்று மாலை அக்கம்பக்கத்தினர் வீட்டில் சிறு சந்திப்பு இருக்கிறது.",
    "என் லேப்டாப் சூடாகிறது, சர்வீஸ் செய்ய வேண்டும்.",
    "விலை ஏறுவதற்கு முன் ரயில் டிக்கெட்டை புக் செய்துவிடுவோம்.",
    "இப்போதுதான் நினைவுக்கு வந்தது, அந்த ஈமெயிலுக்கு பதில் அனுப்பவில்லை.",
]

TA_NEWS = [
    "நிதி அமைச்சர் இன்று பாராளுமன்றத்தில் வருடாந்திர பட்ஜெட்டை தாக்கல் செய்தார்.",
    "இந்த வாரம் பல கடலோர மாவட்டங்களில் கனமழை பெய்யும் என எதிர்பார்க்கப்படுகிறது.",
    "உலகளாவிய போக்கு நேர்மறையாக இருந்ததால் பங்குச்சந்தை உயர்வுடன் தொடங்கியது.",
    "நகரில் சாலை பாதுகாப்பு தொடர்பான புதிய வழிகாட்டுதல்களை நிர்வாகம் அறிவித்துள்ளது.",
    "சிறு தொழில் நிறுவனங்களுக்கான புதிய திட்டத்தை மாநில அரசு தொடங்கியுள்ளது.",
    "இப்பகுதியில் புதிய வகை மீன் இனத்தை விஞ்ஞானிகள் கண்டறிந்துள்ளனர்.",
    "வரவிருக்கும் தொடரின் அட்டவணையை கிரிக்கெட் வாரியம் உறுதி செய்துள்ளது.",
    "புதிய மெட்ரோ பாதை அடுத்த ஆண்டுக்குள் இயங்கத் தொடங்கும் என எதிர்பார்க்கப்படுகிறது.",
    "இந்த காலாண்டில் மத்திய வங்கி வட்டி விகிதங்களை மாற்றவில்லை.",
    "புதிய விலை கொள்கைக்கு எதிராக இப்பகுதி விவசாயிகள் போராட்டம் நடத்துகின்றனர்.",
    "பருவமழைக்கு முன் சுகாதார அமைச்சகம் ஒரு ஆலோசனையை வெளியிட்டுள்ளது.",
    "சிக்னல் மீறல்களுக்கு கடுமையான அபராதத்தை போக்குவரத்து காவல்துறை அறிமுகப்படுத்தியுள்ளது.",
    "இந்த காலாண்டில் நிறுவனத்தின் லாபம் கணிசமாக உயர்ந்துள்ளது.",
    "குடிநீர் விநியோக அமைப்பை மேம்படுத்த உள்ளூர் நிர்வாகம் பணியாற்றி வருகிறது.",
    "பெரிய நெடுஞ்சாலை திட்டத்தை முதலமைச்சர் திறந்து வைத்தார்.",
    "வரும் கல்வியாண்டுக்கான புதிய சேர்க்கை தேதிகளை பல்கலைக்கழகம் அறிவித்தது.",
    "இந்த வார இறுதியில் தலைநகரில் காற்று தரம் மேலும் மோசமடைந்தது.",
    "பயணிகளுக்கான புதிய பாதுகாப்பு நடவடிக்கைகளை விமான நிலைய நிர்வாகம் அறிமுகப்படுத்தியுள்ளது.",
    "கனமழை காரணமாக பல பள்ளிகளுக்கு விடுமுறை அறிவிக்கப்பட்டது.",
    "இந்த ஆண்டு தொழில்நுட்பத் துறையில் பெரிய முதலீடுகள் நடந்தன.",
    "இளம் தொழில்முனைவோருக்கு ஆதரவாக புதிய ஸ்டார்ட்அப் கொள்கை அறிமுகப்படுத்தப்பட்டது.",
    "பண்டிகை காலத்திற்காக கூடுதல் ரயில்களை ரயில்வே அமைச்சகம் அறிவித்தது.",
    "பாலம் பழுது பார்க்கும் பணி அடுத்த மாதம் தொடங்கும் என அதிகாரிகள் உறுதிப்படுத்தினர்.",
    "நீண்ட காலமாக நிலுவையில் இருந்த வழக்கில் நீதிமன்றம் இன்று தீர்ப்பு வழங்கியது.",
    "இந்த வார இறுதியில் நகரில் ஒரு கலாச்சார விழா நடத்தப்படுகிறது.",
    "பல பகுதிகளில் திட்டமிடப்பட்ட பராமரிப்பை மின்சார துறை அறிவித்துள்ளது.",
    "உள்ளூர் விவசாயத்தில் காலநிலை மாற்றத்தின் தாக்கத்தை ஆய்வாளர்கள் ஆராய்ந்து வருகின்றனர்.",
    "அனைத்து வார்டுகளிலும் தூய்மை பணியை நகராட்சி தொடங்கியது.",
    "படுக்கை வசதியை அதிகரிக்க புதிய மருத்துவமனை பிரிவு திறக்கப்பட்டது.",
    "இணைய கட்டணங்களுக்கான புதிய விதிகளை தொலைத்தொடர்பு கட்டுப்பாட்டாளர் முன்மொழிந்துள்ளார்.",
]

TA_QUESTIONS = [
    "நிலையத்திலிருந்து அடுத்த ரயில் எத்தனை மணிக்கு புறப்படும்?",
    "இங்கிருந்து அருகிலுள்ள மருத்துவமனை எவ்வளவு தூரம்?",
    "கடை ஞாயிற்றுக்கிழமை திறந்திருக்குமா என்று தெரியுமா?",
    "கூடுதல் சாவியை எங்கே வைத்தாய்?",
    "இன்று இரவு சாப்பாட்டுக்கு என்ன வாங்கலாம்?",
    "விமான நிலையத்தை அடைய எவ்வளவு நேரம் ஆகும்?",
    "நீ வழக்கமாக ஆபிஸுக்கு எந்த வழியில் செல்வாய்?",
    "நீண்ட வார இறுதிக்கு ஏதாவது திட்டம் இருக்கா?",
    "ஆபிஸ் வைஃபையின் பாஸ்வேர்டு என்ன?",
    "விமான நிலையத்திலிருந்து டாக்ஸி கட்டணம் எவ்வளவு ஆனது?",
    "இந்த ஆப் எப்படி வேலை செய்கிறது என்று சொல்ல முடியுமா?",
    "நாளை காலை நாம் எத்தனை மணிக்கு சந்திப்போம்?",
    "காரை எங்கே நிறுத்தினோம் என்று நினைவிருக்கிறதா?",
    "இரவு உணவுக்கு எத்தனை பேர் வருகிறார்கள்?",
    "இங்கிருந்து பழைய நகரத்திற்கு செல்ல சிறந்த வழி எது?",
]

TA_INSTRUCTIONS = [
    "இரண்டாவது சிக்னலுக்குப் பிறகு இடதுபுறம் திரும்பி நேராகச் செல்லுங்கள்.",
    "இரண்டு ஸ்பூன் சர்க்கரை சேர்த்து நன்றாகக் கலக்கவும்.",
    "பழுது பார்க்கும் முன் மெயின் பவரை அணைக்கவும்.",
    "படிவத்தை நிரப்பி முன் அலுவலகத்தில் சமர்ப்பிக்கவும்.",
    "வலது புறம் உள்ள படிக்கட்டு வழியாக இரண்டாவது தளத்திற்குச் செல்லவும்.",
    "பணத்தைத் திரும்பப் பெற வேண்டுமெனில் ரசீதை பத்திரமாக வைத்திருங்கள்.",
    "முதல் முறையாக பயன்படுத்தும் முன் சாதனத்தை முழுவதுமாக சார்ஜ் செய்யவும்.",
    "ரீசெட் செய்ய பொத்தானை ஐந்து வினாடிகள் அழுத்திப் பிடிக்கவும்.",
    "பக்கத்தின் கீழே கையொப்பமிட்டு என்னிடம் திருப்பி கொடுங்கள்.",
    "முதலில் தண்ணீரை கொதிக்க வையுங்கள், பிறகு தேயிலை சேர்க்கவும்.",
    "வீட்டை விட்டு கிளம்பும் முன் எல்லா ஜன்னல்களையும் மூடுங்கள்.",
    "வாசலில் சரிபார்ப்புக்காக உங்கள் அடையாள அட்டையை தயாராக வைத்திருங்கள்.",
]

TA_CARRIER_NUMBERS = [
    "மீட்டிங் {day} அன்று {time} மணிக்கு வைக்கப்பட்டுள்ளது.",
    "இங்கிருந்து {city} சேர கிட்டத்தட்ட {number} நிமிடம் ஆகும்.",
    "ஆபிஸுக்கு வெளியே {number} பேர் காத்திருக்கிறார்கள்.",
    "{city} செல்லும் ரயில் சரியாக {time} மணிக்கு புறப்படும்.",
    "இந்த வார இறுதிக்கு {number} பேருக்கு டிக்கெட் புக் செய்துவிட்டோம்.",
    "{city} விமானம் {number} நிமிடம் தாமதமானது.",
    "{time} மணிக்குப் பிறகு நான் ஃப்ரீ, அப்போது பேசலாம்.",
    "பார்சல் {number} நாட்களில் வந்து சேர வேண்டும்.",
    "அடுத்த மாதம் {city}-ல் புதிய கிளையை அவர்கள் திறக்கிறார்கள்.",
    "பார்சலின் எடை கிட்டத்தட்ட {number} கிலோ.",
    "அடுத்த {day} நம் {city}-ல் ஒரு குடும்ப விழா இருக்கிறது.",
    "{time} மணி சுமாருக்கு என்னை அழை, நான் ஃப்ரீயாக இருப்பேன்.",
]

TA_CITIES = ["மும்பை", "டெல்லி", "பெங்களூரு", "சென்னை", "ஹைதராபாத்", "புனே", "கொல்கத்தா", "ஜெய்ப்பூர்", "அகமதாபாத்", "லக்னோ", "கொச்சி", "சண்டிகர்"]
TA_DAYS = ["திங்கள்", "செவ்வாய்", "புதன்", "வியாழன்", "வெள்ளி", "சனி", "ஞாயிறு"]
TA_TIMES = ["காலை ஒன்பது", "பத்தரை", "மதியம் பன்னிரண்டு", "மதியம் இரண்டு", "ஐந்துக்கு கால்", "மாலை ஏழு", "எட்டரை"]
TA_NUMBERS = ["இரண்டு", "மூன்று", "ஐந்து", "ஏழு", "பத்து", "பதினைந்து", "இருபது", "முப்பது", "நாற்பத்தைந்து"]


# ---------------------------------------------------------------------------
# Hinglish (hi-en) -- Hindi-English code-mixed, split into a "train" bank
# (voice-assistant commands, matching the on-device use case) and an "eval"
# bank (conversational/news/question/instruction reading, a different
# register/vocabulary on purpose -- see top-level README.org for why the
# eval set is kept lexically distinct from train).
# ---------------------------------------------------------------------------

HIEN_TRAIN_ALARM = [
    "Kal subah saat baje ka alarm laga do.",
    "Alarm ko thoda snooze kar do, paanch minute ke liye.",
    "Mujhe subah paanch baje wake up karna hai, alarm set karo.",
    "Ye alarm delete kar do, ab zaroorat nahi hai.",
    "Weekend ka alarm off kar do please.",
    "Alarm ki ringtone change kar sakte ho kya?",
    "Do alarms set karo, ek saat baje aur ek saade saat baje.",
]

HIEN_TRAIN_REMINDER = [
    "Mujhe shaam ko doctor ke appointment ka reminder laga do.",
    "Reminder set karo ki bill pay karna hai kal tak.",
    "Ek reminder chahiye gym jaane ke liye, subah chhe baje.",
    "Is reminder ko delete kar do, plan cancel ho gaya.",
    "Mujhe yaad dilana ki maa ko call karna hai.",
    "Grocery list ka reminder banao, evening ke liye.",
    "Reminder snooze kar do, ek ghante baad phir se bata dena.",
]

HIEN_TRAIN_CALENDAR = [
    "Mera calendar check karo, kal koi meeting hai kya.",
    "Friday ko dopahar do baje ek event add karo calendar mein.",
    "Is meeting ko calendar se delete kar do.",
    "Agle hafte ka schedule dikhao mujhe.",
    "Calendar mein birthday reminder add kar do, pandrah tareekh ko hai.",
    "Meeting ka time thoda aage badha do, teen baje kar do.",
    "Weekend ke liye koi event schedule nahi hai kya calendar mein?",
]

HIEN_TRAIN_WEATHER = [
    "Aaj ka weather kaisa hai, batao zara.",
    "Kal barish hogi kya, mausam check karo.",
    "Is weekend ka temperature kitna rahega?",
    "Mujhe humidity ka update do, bahar bahut garmi lag rahi hai.",
    "Kya kal umbrella le jaana padega?",
    "Weather forecast dikhao agle teen dino ka.",
    "Aaj shaam ko thand hogi kya?",
]

HIEN_TRAIN_MUSIC = [
    "Mera favourite playlist play kar do.",
    "Volume thoda kam kar do please.",
    "Agla song skip kar do, ye achha nahi lag raha.",
    "Kisi acoustic song ki playlist banao.",
    "Is gaane ko pause kar do do minute ke liye.",
    "Shuffle mode on kar do playlist ka.",
    "Ye song mera favourite hai, isko repeat kar do.",
]

HIEN_TRAIN_MESSAGE = [
    "Mummy ko ek message bhej do, keh do main aa raha hoon.",
    "Naya message aaya hai kya, padh ke sunao.",
    "Is message ka reply kar do, keh do main busy hoon.",
    "Rahul ko message karo, kal ka plan confirm karna hai.",
    "Purana message delete kar do, spam lag raha hai.",
    "Ek voice message record karo office group ke liye.",
    "Notification mute kar do is group ki.",
]

HIEN_TRAIN_CALL = [
    "Papa ko call lagao abhi.",
    "Ye call decline kar do, main meeting mein hoon.",
    "Missed call kiska tha, check karo zara.",
    "Office wapas call back karna hai, number save karo.",
    "Video call start karo, sabko join karna hai.",
    "Call ko speaker par daal do.",
    "Ye number block kar do, spam calls aa rahe hain.",
]

HIEN_TRAIN_NAVIGATION = [
    "Office jaane ka fastest route batao.",
    "Traffic kaisa hai highway par abhi?",
    "Nearest petrol pump kitni door hai?",
    "Navigation start karo airport ke liye.",
    "Rasta change karo, ye route bahut slow hai.",
    "Kitna time lagega ghar pahunchne mein?",
    "GPS location share karo mujhe.",
]

HIEN_TRAIN_SMART_HOME = [
    "Lights off kar do bedroom ki.",
    "AC ka temperature bees degree kar do.",
    "Fan ki speed thodi badha do.",
    "Front door ka camera check karo.",
    "Geyser on kar do, nahane jaana hai.",
    "Battery kitni bachi hai phone ki?",
    "Wifi password kya hai, bata do.",
]

HIEN_TRAIN_GENERAL = [
    "Nearby ek achha restaurant dhoondo.",
    "Cricket match ka score kya hai abhi?",
    "Kal ka petrol price kya hai?",
    "Is movie ki rating kitni hai?",
    "Amazon par order kahan tak pahuncha?",
    "Delivery kab tak aayegi, track karo.",
    "Timer laga do dus minute ka.",
]

HIEN_EVAL_CONVERSATIONAL = [
    "Yaar, aaj office mein bahut kaam tha, thak gaya hoon.",
    "Traffic itna zyada tha ki main ek ghanta late ho gaya.",
    "Weekend pe hum log trip plan kar rahe hain hills ki taraf.",
    "Kal raat wala match dekha tumne? Kitna close tha.",
    "Mujhe lagta hai ye movie itni acchi nahi thi jitni suna tha.",
    "Ghar aate waqt thoda sabzi le lena, khatam ho gayi hai.",
    "Is hafte itni garmi hai ki AC ke bina reh nahi sakte.",
    "College ke din yaad aate hain jab bhi ye gaana bajta hai.",
    "Mera cousin next week Bangalore se aa raha hai milne.",
    "Naye cafe mein filter coffee try ki, kaafi tasty thi.",
    "Exam ka pressure itna hai ki neend hi nahi aa rahi.",
    "Restaurant mein table book karna padega, weekend pe bhaari bheed hoti hai.",
    "Office se nikalte nikalte already andhera ho gaya tha.",
    "Is baar Diwali pe ghar jaake sabse milna hai.",
    "Gym jaana start kiya hai, par consistency maintain karna mushkil hai.",
]

HIEN_EVAL_NEWS = [
    "Government ne naye traffic rules ka elaan kiya hai is hafte.",
    "Stock market aaj thodi girawat ke saath khula.",
    "State mein ek naya expressway project shuru hone wala hai.",
    "Health department ne monsoon se pehle ek advisory jaari ki hai.",
    "Cricket board ne agli series ka schedule confirm kar diya.",
    "Weather department ne is weekend heavy rainfall ka alert diya hai.",
    "City mein pollution levels is hafte kaafi badh gaye hain.",
    "Local administration ne water supply improve karne ka plan banaya hai.",
    "University ne naye admission dates announce kar diye hain.",
    "Officials ne kaha ki bridge repair agle mahine shuru hoga.",
]

HIEN_EVAL_QUESTION = [
    "Station se agli train kab hai, pata hai kya?",
    "Yahan se airport pahunchne mein kitna time lagega?",
    "Tumhe pata hai ye shop Sunday ko khuli rehti hai ya nahi?",
    "Aaj dinner mein kya banayein, koi idea hai?",
    "Long weekend ke liye koi plan bana hai kya?",
    "Tumne spare chaabi kahan rakhi thi?",
    "College se ghar tak ka best route kaunsa hai?",
    "Kitne log aa rahe hain kal dinner pe?",
    "Ye app kaise use karte hain, samjha doge?",
    "Kal subah kitne baje milna hai hum sab ko?",
]

HIEN_EVAL_INSTRUCTION = [
    "Dusre signal ke baad left lo, phir seedha chalte raho.",
    "Form fill karke reception pe jama kar dena.",
    "Pehle paani ubaalo, phir chai patti daalna.",
    "Repair start karne se pehle main power off kar dena.",
    "Right wali stairs se second floor pe chale jaana.",
    "Receipt sambhal ke rakhna, refund ke waqt kaam aayegi.",
    "Gate pe ID card ready rakhna verification ke liye.",
    "Signature kar ke last page mujhe wapas de dena.",
]


def build_hien():
    items = []
    train_idx = 0
    eval_idx = 0

    def add_train(text, category):
        nonlocal train_idx
        train_idx += 1
        items.append({"id": f"hi-en-train-{train_idx:04d}", "text": text, "category": category, "split": "train"})

    def add_eval(text, category):
        nonlocal eval_idx
        eval_idx += 1
        items.append({"id": f"hi-en-eval-{eval_idx:04d}", "text": text, "category": category, "split": "eval"})

    for category, sentences in [
        ("alarm", HIEN_TRAIN_ALARM),
        ("reminder", HIEN_TRAIN_REMINDER),
        ("calendar", HIEN_TRAIN_CALENDAR),
        ("weather", HIEN_TRAIN_WEATHER),
        ("music", HIEN_TRAIN_MUSIC),
        ("message", HIEN_TRAIN_MESSAGE),
        ("call", HIEN_TRAIN_CALL),
        ("navigation", HIEN_TRAIN_NAVIGATION),
        ("smart_home", HIEN_TRAIN_SMART_HOME),
        ("general", HIEN_TRAIN_GENERAL),
    ]:
        for t in sentences:
            add_train(t, category)

    for category, sentences in [
        ("conversational", HIEN_EVAL_CONVERSATIONAL),
        ("news", HIEN_EVAL_NEWS),
        ("question", HIEN_EVAL_QUESTION),
        ("instruction", HIEN_EVAL_INSTRUCTION),
    ]:
        for t in sentences:
            add_eval(t, category)

    return items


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
    ta = build("ta", TA_CONVERSATIONAL, TA_NEWS, TA_QUESTIONS, TA_INSTRUCTIONS,
                TA_CARRIER_NUMBERS, TA_CITIES, TA_DAYS, TA_TIMES, TA_NUMBERS)
    hien = build_hien()

    (HERE / "en-in.json").write_text(json.dumps(en, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (HERE / "hi.json").write_text(json.dumps(hi, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (HERE / "ta.json").write_text(json.dumps(ta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (HERE / "hi-en.json").write_text(json.dumps(hien, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"en-in.json: {len(en)} prompts")
    print(f"hi.json:    {len(hi)} prompts")
    print(f"ta.json:    {len(ta)} prompts")
    n_train = sum(1 for p in hien if p["split"] == "train")
    n_eval = sum(1 for p in hien if p["split"] == "eval")
    print(f"hi-en.json: {len(hien)} prompts ({n_train} train, {n_eval} eval)")


if __name__ == "__main__":
    main()
