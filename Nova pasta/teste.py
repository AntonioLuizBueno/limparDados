
# Solicita ao usuário um número
numero = float(input("Número: "))

# Verifica e exibe o tipo do número
if numero > 0:
   print(f"O número é positivo: {numero}")
elif numero == 0:
   print(f"O número é nulo: {numero}")
else:
   print(f"O número é negativo: {numero}")

