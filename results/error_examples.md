# Exemplos de erros (gerado por scripts/error_analysis.py)


## inválida: mal_formatada (0)


## inválida: comprimento (795)

- qwen2.5:3b M0 [main_v2] alvo=casou | histórico: (vazio) | resposta: `PALAVRA: ABACAX`
- qwen2.5:3b M1 [main_v2] alvo=casou | histórico: (vazio) | resposta: `PALAVRA: ABACAX`
- qwen2.5:3b M2 [main_v2] alvo=comeu | histórico: MUITO=YYBBY | resposta: `PALAVRA: COMO`

## inválida: fora_do_dicionario (1522)

- qwen2.5:3b M2 [main_v2] alvo=casou | histórico: MUITO=BYBBY | resposta: `PALAVRA: SOURO`
- qwen2.5:3b M2 [main_v2] alvo=comeu | histórico: MUITO=YYBBY | resposta: `PALAVRA: SOMEU`
- qwen2.5:3b M2 [main_v2] alvo=comeu | histórico: MUITO=YYBBY DOMOU=BGGBG | resposta: `PALAVRA: COMOÚ`

## violação: ignora_verde (592)

- qwen2.5:3b M2 [main_v2] alvo=ponha | histórico: MUITO=BBBBY SOBRE=BGBBB COLHA=BGBGG | resposta: `PALAVRA: COISA`
- qwen2.5:3b M2 [main_v2] alvo=entro | histórico: MUITO=BBBYG TROCO=YYBBG ASTRO=BBGGG | resposta: `PALAVRA: TROTE`
- qwen2.5:3b M2 [main_v2] alvo=netos | histórico: MUITO=BBBYY TROCA=YBYBB FOTOS=BBGGG | resposta: `PALAVRA: TOSTO`

## violação: reusa_excluida (1426)

- qwen2.5:3b M2 [main_v2] alvo=ponha | histórico: MUITO=BBBBY SOBRE=BGBBB COLHA=BGBGG | resposta: `PALAVRA: COISA`
- qwen2.5:3b M2 [main_v2] alvo=gesto | histórico: MUITO=BBBGG CERTO=BGBGG SENTO=YGBGG | resposta: `PALAVRA: SENTO`
- qwen2.5:3b M2 [main_v2] alvo=donos | histórico: MUITO=BBBBY SOBRE=YGBBB NOVAS=YGBBG | resposta: `PALAVRA: DONAS`

## violação: posicao_proibida (1084)

- qwen2.5:3b M2 [main_v2] alvo=casco | histórico: MUITO=BBBBG CORPO=GBBBG CACHO=GGYBG | resposta: `PALAVRA: CACAO`
- qwen2.5:3b M2 [main_v2] alvo=regem | histórico: MUITO=YBBBB FALAM=BBBBG ZEREM=BGYGG REMEM=GGBGG | resposta: `PALAVRA: REMEM`
- qwen2.5:3b M2 [main_v2] alvo=gesto | histórico: MUITO=BBBGG CERTO=BGBGG SENTO=YGBGG | resposta: `PALAVRA: SENTO`

## violação: ignora_amarela (924)

- qwen2.5:3b M2 [main_v2] alvo=ponha | histórico: MUITO=BBBBY SOBRE=BGBBB COLHA=BGBGG | resposta: `PALAVRA: COISA`
- qwen2.5:3b M2 [main_v2] alvo=comia | histórico: MUITO=YBYBY IMPOR=YYBYB COMEI=GGGBY | resposta: `PALAVRA: COMER`
- qwen2.5:3b M2 [main_v2] alvo=salao | histórico: MUITO=BBBBG CORPO=BBBBG | resposta: `PALAVRA: SABER`

## violação: excede_contagem (342)

- qwen2.5:3b M2 [main_v2] alvo=casco | histórico: MUITO=BBBBG CORPO=GBBBG CACHO=GGYBG CACAO=GGYBG | resposta: `PALAVRA: CACAO`
- qwen2.5:3b M2 [main_v2] alvo=regem | histórico: MUITO=YBBBB FALAM=BBBBG ZEREM=BGYGG REMEM=GGBGG | resposta: `PALAVRA: REMEM`
- qwen2.5:3b M2 [main_v2] alvo=entro | histórico: MUITO=BBBYG TROCO=YYBBG ASTRO=BBGGG TROTE=YYYBY | resposta: `PALAVRA: TROTE`

## violação: repete_tentativa (930)

- qwen2.5:3b M2 [main_v2] alvo=casco | histórico: MUITO=BBBBG CORPO=GBBBG CACHO=GGYBG CACAO=GGYBG | resposta: `PALAVRA: CACAO`
- qwen2.5:3b M2 [main_v2] alvo=ponha | histórico: MUITO=BBBBY SOBRE=BGBBB COLHA=BGBGG COISA=BGBBG | resposta: `PALAVRA: COISA`
- qwen2.5:3b M2 [main_v2] alvo=regem | histórico: MUITO=YBBBB FALAM=BBBBG ZEREM=BGYGG REMEM=GGBGG | resposta: `PALAVRA: REMEM`
