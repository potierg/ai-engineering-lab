# Context Manager — Design

## Responsibilities

Describe the responsibilities of the Context Manager.

## Questions

- Qu'est-ce qui ne doit jamais arriver ?
- Qu'est-ce qui doit toujours être préservé ?
- Qu'est-ce que je dois garantir en sortie ?
- Dans quelles conditions dois-je refuser l'exécution ?
- Quelles données ne doivent jamais être modifiées ?

Que doit-il se passer lorsque le contexte obligatoire dépasse le budget ?
Comment garantir que le texte compté est celui réellement envoyé ?
Que faire si deux éléments possèdent la même priorité ?
Le Context Manager doit-il modifier les données originales ?

## Invariants

1. allowed = false lorsque le contexte obligatoire dépasse le budget
2. Dois retourner le contexte complet tel qu'il sera envoyé à l'API
3. Si 2 éléments posséde la méme priorité on les ajoute si le budget le permet, sinon on ajoute le premier dans la liste si le budget le permet
4. Le contexte manager ne dois rien modifier, juste séléctionner ce qui rentre dans le budget par priorité
5. Le budget ne dois jamais dépasser
6. En sortie je dois garantir la liste des éléments, le cout en token et le budget restant
7. Un budget négatif ou identifiant dupliqué dois bloquer l'éxécution, exception
8. Si un élément est trop volumineux ou l'ignore et on continue l'éxécution avec des éléments moins prioritaire

## Responsabilité

Le Contexte Manager recois une liste d'élément comprenant un identifiant unique, un role, un contenu textuel, la priorité et indicateur si l'élément est obligatoire, il recois aussi la limite de budget. 

Il est responsable de la sélection, de l'assemblage et du comptage des tokens du contexte final, dans le respect des invariants définis.

* Il doit retourner :
* Le contenu final destiné à l'API.
* Le nombre de tokens du contenu assemblé.
* Le budget restant.
* Les éléments sélectionnés.
* Les éléments exclus.
* La décision d'autorisation.
* La raison du refus, le cas échéant.

Le Context Manager ne doit pas modifier les données originales, effectuer d'appel LLM, modifier le budget alloué ou décider d'une stratégie alternative en cas de refus. Ces décisions relèvent de l'orchestrateur.