"""Reviewed mechanical asset digests shared by training and material verification."""


# Reviewed mechanical instructions: no examples, personal facts or fitted values.
# A new instructional recipe requires code review and its own source validator.
MECHANICAL_ASSETS = {
    'persona.md': '9e19c78e0fde2598bf64be844b352ba890bfa06eea7730d4eaaaee51df513da0',
    'scenarios/group_chat.md': 'f92f0d797d5084930e8a6f1683f1848f1ae2b01a381fbe26cf8bce46ab61b2cc',
    'scenarios/friend.md': '486038a49bdcb864ce74766c16c256c5c77ebe978648c0fa531e492039f01d13',
}
GENERIC_PROFILE = 'c738e8701d4c5062eb9357e4e15a497b017cb006cc5430aacbace6e28c66da1e'
CONVERSATION_ASSETS = {**MECHANICAL_ASSETS,
    'persona.md': 'a81bffb7a7a8eb529fbee42f2319c6228341c9a5fd71a860071dd6cc501a81fc'}
GENERATOR_RECIPES = {
    'mechanical': MECHANICAL_ASSETS,
    'conversation': CONVERSATION_ASSETS,
    'conversation_partner': {**MECHANICAL_ASSETS,
        'persona.md': '894d05c3f901416fa2d4b87e73b1c97728444e76b4c395c81b1e865375ef798a'},
    'conversation_rhythm': {**MECHANICAL_ASSETS,
        'persona.md': '91bb955d25ec28df81cdd98744e699a1329d599aea72b6c0eee7f43cb41da1fc'},
    'conversation_rhythm_single_example': {**MECHANICAL_ASSETS,
        'persona.md': '8657ba44d0ae25b89c0931ec4148cd0bda4d3cf632f86b390fae283481fcfb5b'},
    'conversation_rhythm_self_evidence': {**MECHANICAL_ASSETS,
        'persona.md': '4f837a8c15feba586aa97e6bc541ca61d187ed126e89dd3ac2fd0c8c9741e3d8'},
    'conversation_rhythm_known_consistency': {**MECHANICAL_ASSETS,
        'persona.md': 'e4d6200670b47c058fdaeff0aaacc0e3ad0bc8aa950fe2028828160173802b01'},
    'conversation_rhythm_fact_boundary': {**MECHANICAL_ASSETS,
        'persona.md': 'b045e0f5d9620628a5ed4973c7df56275525b0ceef325681ca8898ae35fd8f7e'},
    'conversation_rhythm_group_intent': {**MECHANICAL_ASSETS,
        'persona.md': 'b045e0f5d9620628a5ed4973c7df56275525b0ceef325681ca8898ae35fd8f7e',
        'scenarios/group_chat.md':
            '580809c78d2faa4e68e7c946fdd95732e72c8360d14556fd7748c554faa18a98'},
    'conversation_rhythm_group_grounded': {**MECHANICAL_ASSETS,
        'persona.md': '7e7497beab998387fadc71315024129bde0e492c3a4953947ad691552cca8f2f',
        'scenarios/group_chat.md':
            '9c8e68bdc36dc1c47e321c5a19049b15f6bdbf0eb3e877f4ccc1ca5c0ec43f78'},
    'conversation_rhythm_private_grounded': {**MECHANICAL_ASSETS,
        'persona.md': '7e7497beab998387fadc71315024129bde0e492c3a4953947ad691552cca8f2f',
        'scenarios/group_chat.md':
            '9c8e68bdc36dc1c47e321c5a19049b15f6bdbf0eb3e877f4ccc1ca5c0ec43f78',
        'scenarios/friend.md':
            'b193621f5aa29c474d42848cf43a2c265107e920aed0c07054ecb32b090fb63d'},
    'conversation_rhythm_private_turn_grounded': {**MECHANICAL_ASSETS,
        'persona.md': '7e7497beab998387fadc71315024129bde0e492c3a4953947ad691552cca8f2f',
        'scenarios/group_chat.md':
            '9c8e68bdc36dc1c47e321c5a19049b15f6bdbf0eb3e877f4ccc1ca5c0ec43f78',
        'scenarios/friend.md':
            '3a38891d4aec56e4d07df10218a23e164cfa46aa9af58e0b05f02f971eb6e42f'},
    'conversation_rhythm_private_fact_grounded': {**MECHANICAL_ASSETS,
        'persona.md': '7e7497beab998387fadc71315024129bde0e492c3a4953947ad691552cca8f2f',
        'scenarios/group_chat.md':
            '9c8e68bdc36dc1c47e321c5a19049b15f6bdbf0eb3e877f4ccc1ca5c0ec43f78',
        'scenarios/friend.md':
            'e3a2ad6868ed3e8190334b1bfffa42e20d4f43a55294020f475232714a0487b6'},
    'conversation_rhythm_private_consistent': {**MECHANICAL_ASSETS,
        'persona.md': '728d811c375557680cfe7b953d8e33ae41be1633447098fe247c8b48401b9a58',
        'scenarios/group_chat.md': '9c8e68bdc36dc1c47e321c5a19049b15f6bdbf0eb3e877f4ccc1ca5c0ec43f78',
        'scenarios/friend.md': 'e3a2ad6868ed3e8190334b1bfffa42e20d4f43a55294020f475232714a0487b6',
    },
    'conversation_rhythm_group_receive': {**MECHANICAL_ASSETS,
        'persona.md': '728d811c375557680cfe7b953d8e33ae41be1633447098fe247c8b48401b9a58',
        'scenarios/group_chat.md': 'ec3cd78b6dfabd7490a97c23c5050c1e6324d1fb04e648c1e7187f4f1232f2d9',
        'scenarios/friend.md': 'e3a2ad6868ed3e8190334b1bfffa42e20d4f43a55294020f475232714a0487b6',
    },
    'conversation_rhythm_group_no_punchline': {**MECHANICAL_ASSETS,
        'persona.md': '728d811c375557680cfe7b953d8e33ae41be1633447098fe247c8b48401b9a58',
        'scenarios/group_chat.md': 'ae5a98e9ff8d2b87fb0dfa2e6323b5d72bb9c5dbd8ef68cba1d6287ee90b4011',
        'scenarios/friend.md': 'e3a2ad6868ed3e8190334b1bfffa42e20d4f43a55294020f475232714a0487b6',
    },
    'conversation_rhythm_group_final_pass': {**MECHANICAL_ASSETS,
        'persona.md': '728d811c375557680cfe7b953d8e33ae41be1633447098fe247c8b48401b9a58',
        'scenarios/group_chat.md': '9a0de6312da0e7f82ca76e1a3d25d4272c0201d6a4f685bb9c66205aabb2e15b',
        'scenarios/friend.md': 'e3a2ad6868ed3e8190334b1bfffa42e20d4f43a55294020f475232714a0487b6',
    },
    'conversation_rhythm_group_preserve_turn': {**MECHANICAL_ASSETS,
        'persona.md': '728d811c375557680cfe7b953d8e33ae41be1633447098fe247c8b48401b9a58',
        'scenarios/group_chat.md': 'b6325ad3c5f01ab024b03dbaf0904caadaae3f9fb3304485c5535b34e2156f59',
        'scenarios/friend.md': 'e3a2ad6868ed3e8190334b1bfffa42e20d4f43a55294020f475232714a0487b6',
    },
    'conversation_rhythm_group_stance_scope': {**MECHANICAL_ASSETS,
        'persona.md': '94255739e28190b0ec7f2146dce868e890f0023c95ed21bdefe1aec845f4298d',
        'scenarios/group_chat.md': 'b6325ad3c5f01ab024b03dbaf0904caadaae3f9fb3304485c5535b34e2156f59',
        'scenarios/friend.md': 'e3a2ad6868ed3e8190334b1bfffa42e20d4f43a55294020f475232714a0487b6',
    },
    'conversation_rhythm_group_feedback_scoped': {**MECHANICAL_ASSETS,
        'persona.md': '94255739e28190b0ec7f2146dce868e890f0023c95ed21bdefe1aec845f4298d',
        'scenarios/group_chat.md': 'b6325ad3c5f01ab024b03dbaf0904caadaae3f9fb3304485c5535b34e2156f59',
        'scenarios/friend.md': 'e3a2ad6868ed3e8190334b1bfffa42e20d4f43a55294020f475232714a0487b6',
        'scenarios/group_feedback.md': '60c7d687a186ecfcef5d261d54a8543af4c6badcaf0522562ceeebf3910ffefd',
    },
    'conversation_rhythm_group_feedback_action': {**MECHANICAL_ASSETS,
        'persona.md': '94255739e28190b0ec7f2146dce868e890f0023c95ed21bdefe1aec845f4298d',
        'scenarios/group_chat.md': '4204514c43bbd521b7d58dd749ffe069b2cf27044718c21564830be4bc813254',
        'scenarios/friend.md': 'e3a2ad6868ed3e8190334b1bfffa42e20d4f43a55294020f475232714a0487b6',
    },
    'conversation_rhythm_group_debate': {**MECHANICAL_ASSETS,
        'persona.md': '94255739e28190b0ec7f2146dce868e890f0023c95ed21bdefe1aec845f4298d',
        'scenarios/group_chat.md': '0c568396e4e07b48b1d604003fb9e03163f2cffed896e6df7bad7e4c8ff52476',
        'scenarios/friend.md': 'e3a2ad6868ed3e8190334b1bfffa42e20d4f43a55294020f475232714a0487b6',
    },
    'conversation_rhythm_group_debate_before_turn': {**MECHANICAL_ASSETS,
        'persona.md': '94255739e28190b0ec7f2146dce868e890f0023c95ed21bdefe1aec845f4298d',
        'scenarios/group_chat.md': 'e13347e25906e92f07848db2260ebd0cb453571cff4d83af85048c18a367f5fe',
        'scenarios/friend.md': 'e3a2ad6868ed3e8190334b1bfffa42e20d4f43a55294020f475232714a0487b6',
    },
    'conversation_rhythm_group_boundary': {**MECHANICAL_ASSETS,
        'persona.md': '4f5a4a54f99757236ecf26617409561c57e50fe0073d6e11f3591c82b9d4d807',
        'scenarios/group_chat.md': 'ec3cd78b6dfabd7490a97c23c5050c1e6324d1fb04e648c1e7187f4f1232f2d9',
        'scenarios/friend.md': 'e3a2ad6868ed3e8190334b1bfffa42e20d4f43a55294020f475232714a0487b6',
    },
    'conversation_rhythm_group_specific': {**MECHANICAL_ASSETS,
        'persona.md': '728d811c375557680cfe7b953d8e33ae41be1633447098fe247c8b48401b9a58',
        'scenarios/group_chat.md': 'f3a4b73edaf32d1a6493af5e0c25739c67a3db08eef244836aa98921f629d3ad',
        'scenarios/friend.md': 'e3a2ad6868ed3e8190334b1bfffa42e20d4f43a55294020f475232714a0487b6',
    },
    'conversation_rhythm_group_echo': {**MECHANICAL_ASSETS,
        'persona.md': '728d811c375557680cfe7b953d8e33ae41be1633447098fe247c8b48401b9a58',
        'scenarios/group_chat.md': 'cc23af41556e8553e2aba0946a529088186be282e1e10d2bb85de439d47743b6',
        'scenarios/friend.md': 'e3a2ad6868ed3e8190334b1bfffa42e20d4f43a55294020f475232714a0487b6',
    },
    'conversation_rhythm_group_direct': {**MECHANICAL_ASSETS,
        'persona.md': '728d811c375557680cfe7b953d8e33ae41be1633447098fe247c8b48401b9a58',
        'scenarios/group_chat.md': '00c3a8db9be845e2c8906814d1946e749514d746aaf3e6ac108b417485acdfab',
        'scenarios/friend.md': 'e3a2ad6868ed3e8190334b1bfffa42e20d4f43a55294020f475232714a0487b6',
    },
    'conversation_rhythm_group_recipient': {**MECHANICAL_ASSETS,
        'persona.md': 'b045e0f5d9620628a5ed4973c7df56275525b0ceef325681ca8898ae35fd8f7e',
        'scenarios/group_chat.md':
            '9c8e68bdc36dc1c47e321c5a19049b15f6bdbf0eb3e877f4ccc1ca5c0ec43f78'},
    'conversation_rhythm_group_plain': {**MECHANICAL_ASSETS,
        'persona.md': 'b045e0f5d9620628a5ed4973c7df56275525b0ceef325681ca8898ae35fd8f7e',
        'scenarios/group_chat.md':
            '23eaa7a736cd0f485a17c2c141747fc714934d1cee7909c6af55c6527d161e82'},
    'conversation_rhythm_group_interaction': {**MECHANICAL_ASSETS,
        'persona.md': 'b045e0f5d9620628a5ed4973c7df56275525b0ceef325681ca8898ae35fd8f7e',
        'scenarios/group_chat.md':
            'f443f64f182a1526fa492615c0425ea537cad61d7f6d3343bc463d747baef573'},
    'conversation_rhythm_group_stance': {**MECHANICAL_ASSETS,
        'persona.md': 'b045e0f5d9620628a5ed4973c7df56275525b0ceef325681ca8898ae35fd8f7e',
        'scenarios/group_chat.md':
            'd5b999efd96272381484d1792ae6f8876fea025104c70cfcaa3c14f8f225fa12'},
    'conversation_rhythm_group_reply': {**MECHANICAL_ASSETS,
        'persona.md': 'b045e0f5d9620628a5ed4973c7df56275525b0ceef325681ca8898ae35fd8f7e',
        'scenarios/group_chat.md':
            '96dc8c97964886501d99a78bfa6b2110f021ebd1bdcd66c74ab28937f0a84ffe'},
    'conversation_rhythm_group_turn': {**MECHANICAL_ASSETS,
        'persona.md': '2bf0c02b16cff8b4d36b526b3c858031d65e25c0f44216b4fe200b716f404606',
        'scenarios/group_chat.md':
            '96dc8c97964886501d99a78bfa6b2110f021ebd1bdcd66c74ab28937f0a84ffe'},
    'conversation_rhythm_group_participation': {**MECHANICAL_ASSETS,
        'persona.md': '100731b814021ed0785145440eeb445021c17e51c438fc9947790339c3226897',
        'scenarios/group_chat.md':
            '96dc8c97964886501d99a78bfa6b2110f021ebd1bdcd66c74ab28937f0a84ffe'},
    'conversation_rhythm_private_intent': {**MECHANICAL_ASSETS,
        'persona.md': 'b045e0f5d9620628a5ed4973c7df56275525b0ceef325681ca8898ae35fd8f7e',
        'scenarios/friend.md':
            'c9d5eca015ea91bad1bd0b6084df66e2049506fc9fe0e10b2a5ab6bdd5ce7003'},
    'conversation_rhythm_private_banter': {**MECHANICAL_ASSETS,
        'persona.md': 'b045e0f5d9620628a5ed4973c7df56275525b0ceef325681ca8898ae35fd8f7e',
        'scenarios/friend.md':
            '32dff7526fffb75d4024d1c3b2f8ee521c502755a8e69acbcef5f20d1c089afd'},
    'conversation_rhythm_private_style_source': {**MECHANICAL_ASSETS,
        'persona.md': '9baa8dc9a65ebc94153deebc8625e3151668c6651fa69102e0e04268d55cbf95',
        'scenarios/friend.md':
            '32dff7526fffb75d4024d1c3b2f8ee521c502755a8e69acbcef5f20d1c089afd'},
    'conversation_rhythm_emotion_scale': {**MECHANICAL_ASSETS,
        'persona.md': '311671d6ebc81c2f155a887b75ba82338c1000b3d6ba0ec78f73c49db853861d'},
    'conversation_rhythm_emotion_patience': {**MECHANICAL_ASSETS,
        'persona.md': '0a1d8b9401adcd49b1ee1eef1abc391a161aee957c93e96eefb875138213130d'},
    'conversation_rhythm_pending_question': {**MECHANICAL_ASSETS,
        'persona.md': '22d60ca105bf8102e6429593dd2944196c2570bb1445a51f54cab78a12545ff0'},
    'conversation_rhythm_banter': {**MECHANICAL_ASSETS,
        'persona.md': '5fc85142f962cd35da1150e0105e62589b4414c9559006c4458b28df29b7bff0'},
    'conversation_rhythm_unsettled': {**MECHANICAL_ASSETS,
        'persona.md': '17d2c97bd8c87c40c2458d41ccf0c76fe2a351b2aa3ae08d4f982178fda63967'},
    'conversation_rhythm_action_state': {**MECHANICAL_ASSETS,
        'persona.md': '461e4f492091e08cc6e996dee654d3f6f69d0ab9786cc1223c2c8d6426ede30e'},
    'conversation_rhythm_acknowledgment': {**MECHANICAL_ASSETS,
        'persona.md': '84b1405926c4f0376aa3731684b8ea815ac678596277eb50442b43e845742115'},
    'conversation_rhythm_participant_action': {**MECHANICAL_ASSETS,
        'persona.md': 'c0e9b9c8b5213c8ea34ee13b75cfda5e6550a1c34950484f7edd0ca4e2612292'},
    'conversation_rhythm_speaker_ownership': {**MECHANICAL_ASSETS,
        'persona.md': 'f89cc727521a207bb77eecbe02d293b244df31c341b7c553e4c620cb4313e4be'},
    'conversation_rhythm_action_roles': {**MECHANICAL_ASSETS,
        'persona.md': 'a58cdfdd4466b9c865b4ddad9984dded23e09c613f5761347be18ad2d8389f24'},
    'conversation_rhythm_role_continuity': {**MECHANICAL_ASSETS,
        'persona.md': 'c0e4dd0523823d361941ad2214243551bc9eb6c68df7ed0d762005f623894406'},
    'conversation_rhythm_current_intent': {**MECHANICAL_ASSETS,
        'persona.md': 'fdc2ee1b1e5b22849d98ff1800a6af32c7ba8f0c1de77849b98272bb98f3f2d2'},
    'conversation_rhythm_partner': {**MECHANICAL_ASSETS,
        'persona.md': '5041c133e6186f9490858d703b021f5eb22f8ab2d73e8631fdb875a51149114b'},
}
GENERATOR_RECIPES['conversation_rhythm_group_bot_followup'] = {
    **GENERATOR_RECIPES['conversation_rhythm_group_feedback_scoped'],
    'scenarios/group_bot_followup.md': '8df6a070033748d19d68ebc2bf3166880f5c226b44e54819e6bc335c32264eca',
}
GENERATOR_RECIPES['conversation_rhythm_current_content'] = {
    **GENERATOR_RECIPES['conversation_rhythm_group_feedback_scoped'],
    'persona.md': '0376239607f2253b2992564296e32c7a794e15bbfc8b3aaf07823e9b01e18ce1',
}
GENERATOR_RECIPES['conversation_rhythm_group_grounded_turn'] = {
    **GENERATOR_RECIPES['conversation_rhythm_group_feedback_scoped'],
    'scenarios/group_chat.md': 'da2e1c8314621502f88039090e59e27e16780cd08a46a98c58f080353219ceac',
}
GENERATOR_RECIPES['conversation_rhythm_group_shared_knowledge'] = {
    **GENERATOR_RECIPES['conversation_rhythm_group_feedback_scoped'],
    'scenarios/group_chat.md': '34264a5cfbb49a3656f5b41f3fdc9539562269e948083aed5cbafcbd505bcb83',
}
GENERATOR_RECIPES['conversation_rhythm_group_inquiry'] = {
    **GENERATOR_RECIPES['conversation_rhythm_group_feedback_scoped'],
    'scenarios/group_chat.md': '62dbc4c772c8327ef9ee268a7d0721779b5439e1211b60c013a4b45b2b520366',
}
GENERATOR_RECIPES['conversation_rhythm_group_inquiry_intent'] = {
    **GENERATOR_RECIPES['conversation_rhythm_group_feedback_scoped'],
    'scenarios/group_chat.md': 'f183bb66195700aae51e25b5e42d96177d3a5580f685bf2ee5eb3a9c3ed732de',
}
GENERATOR_RECIPES['conversation_rhythm_group_inquiry_reply'] = {
    **GENERATOR_RECIPES['conversation_rhythm_group_feedback_scoped'],
    'scenarios/group_chat.md': '684c56db0645258cc420f5404fd19cc63ff038016c76cb162f91b0ff0a8830f2',
}
GENERATOR_RECIPES['conversation_rhythm_group_inquiry_answer_first'] = {
    **GENERATOR_RECIPES['conversation_rhythm_group_feedback_scoped'],
    'scenarios/group_chat.md': '6823d120de03ad80c58a3af703cc85bda0e0af95ad26c257feb0f5b2caff3eaf',
}
GENERATOR_RECIPES['conversation_rhythm_group_pending_turn'] = {
    **GENERATOR_RECIPES['conversation_rhythm_group_inquiry_answer_first'],
    'scenarios/group_chat.md': '9c904eaa11acebd45c6a89715d4961abd8a75b3d9e541e1d7a61474a6c4952ed',
}
GENERATOR_RECIPES['conversation_rhythm_group_directed_pending'] = {
    **GENERATOR_RECIPES['conversation_rhythm_group_inquiry_answer_first'],
    'scenarios/group_chat.md': '6cf4e31ef01bf0aaa8883d47398583ed7e163ff3496543077f4ce48ec7eef3d6',
}
GENERATOR_RECIPES['conversation_rhythm_group_followup_partial_answer'] = {
    **GENERATOR_RECIPES['conversation_rhythm_group_inquiry_answer_first'],
    'scenarios/group_chat.md': '4b991035488b310cef5e8408351480c016a31c1673cafb16171923e7bc91937e',
}
GENERATOR_RECIPES['conversation_rhythm_group_preserve_reported_uncertainty'] = {
    **GENERATOR_RECIPES['conversation_rhythm_group_inquiry_answer_first'],
    'scenarios/group_chat.md': '6a93b5ca7e7f4fe55ac118f31f747fa7c474bd89ef368bb7c618e72b14e23b96',
}
GENERATOR_RECIPES['conversation_rhythm_group_content_acknowledge'] = {
    **GENERATOR_RECIPES['conversation_rhythm_group_inquiry_answer_first'],
    'scenarios/group_chat.md': '82ec0bdc7404a5cd0a16efb7a617dadd5a9ac60ac982cfcb10ee0c5486b93d0d',
}
GENERATOR_RECIPES['conversation_rhythm_group_fact_boundary'] = {
    **GENERATOR_RECIPES['conversation_rhythm_group_inquiry_answer_first'],
    'scenarios/group_chat.md': '7f0b2f84c53008b870ccd88b2e710a885447f17df8ef9aed12ff420e054e7733',
}
GENERATOR_RECIPES['conversation_rhythm_group_humor_reuse'] = {
    **GENERATOR_RECIPES['conversation_rhythm_group_inquiry_answer_first'],
    'scenarios/group_chat.md': '320b9790c425a32c5da8a676eee095965ac7323d9c42ddd9157a050887d8dc7a',
}
GENERATOR_RECIPES['conversation_rhythm_group_reply_anchor'] = {
    **GENERATOR_RECIPES['conversation_rhythm_group_inquiry_answer_first'],
    'scenarios/group_chat.md': 'f319bf64a6461d4702e9873d4cb7cde1b616a9e3954f494b4a7a154cf1a00cad',
}
GENERIC_JUDGE_TEMPLATE = '487b491f3609781dbee516c9b944a3dd0117922e21bd6af3b6f1afd70a0f6ac2'
