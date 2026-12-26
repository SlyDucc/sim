extern bool nondet_bool();

int main() {
  int ticks[2]{};
  int* tick = ticks + nondet_bool();
  *tick = 1;
}
