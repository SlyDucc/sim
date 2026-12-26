// Default material catalog. The agent integration checks this table against its catalog inputs.
constexpr std::string_view kNames[] = {
    "air", "bedrock", "fire", "smoke", "ash", "rock", "sand", "soil", "clay", "mud", "brick", "glass", "seed", "plant",
    "fruit", "rot", "wood", "metal", "chargedmetal", "water", "ice", "steam", "vapor", "oil"
};
constexpr int kSlots = 2;
constexpr int kEmits = 3;
struct CatalogData {
  std::array<int8_t, 24> state = {3, 0, 3, 3, 1, 0, 1, 1, 1, 2, 0, 0, 1, 0, 0, 1, 0, 0, 0, 2, 0, 3, 3, 2};
  std::array<float, 24> density = {1.2f, 5000.0f, 1.0f, 1.0f, 800.0f, 2700.0f, 1600.0f, 1200.0f, 1400.0f, 1600.0f,
      2000.0f, 2500.0f, 900.0f, 800.0f, 900.0f, 900.0f, 600.0f, 8000.0f, 8000.0f, 1000.0f, 917.0f, 0.6f, 0.7f, 800.0f};
  std::array<float, 24> viscosity = table<float, 24>(0.0f, {{9, 5.0f}, {19, 0.001f}, {23, 0.05f}});
  std::array<int32_t, 24> span = table<int32_t, 24>(0, {{1, 100}, {5, 2}, {10, 2}, {11, 1}, {16, 3}});
  std::array<int32_t, 24> break_into = table<int32_t, 24>(-1, {{10, 8}, {11, 6}, {16, 4}});
  std::array<int8_t, 24> unsupported = table<int8_t, 24>(0, {{10, 1}, {11, 1}, {16, 1}});
  std::array<float, 24> start_temp = table<float, 24>(20.0f, {{2, 800.0f}, {3, 50.0f}, {4, 30.0f}, {20, 0.0f}, {21,
      100.0f}, {22, 25.0f}});
  std::array<float, 24> heat_capacity = {1000.0f, 800.0f, 1000.0f, 1000.0f, 800.0f, 800.0f, 800.0f, 900.0f, 900.0f,
      2000.0f, 1000.0f, 1000.0f, 1500.0f, 1000.0f, 1000.0f, 1000.0f, 1000.0f, 1000.0f, 1000.0f, 4200.0f, 2100.0f,
      2000.0f, 2000.0f, 1900.0f};
  std::array<float, 24> transparency = table<float, 24>(0.0f, {{0, 1.0f}, {2, 0.5f}, {3, 0.3f}, {9, 0.1f}, {11, 0.9f},
      {19, 0.8f}, {20, 0.5f}, {21, 0.9f}, {22, 0.7f}, {23, 0.2f}});
  std::array<float, 24> diffusivity = {2.1666667e-05f, 2.5e-07f, 5e-05f, 2.6e-05f, 7.8125e-07f, 1.3888889e-06f,
      6.25e-07f, 4.6296296e-07f, 4.7619048e-07f, 2.5e-07f, 5e-07f, 4e-07f, 1.4814815e-07f, 2.5e-07f, 3.3333333e-07f,
      3.3333333e-07f, 2.5e-07f, 6.25e-06f, 6.25e-06f, 1.4285715e-07f, 1.1424418e-06f, 2.1666667e-05f, 1.8571429e-05f,
      9.868421e-08f};
  std::array<float, 24> temp_high = table<float, 24>(kInfinity, {{19, 100.0f}, {20, 0.0f}});
  std::array<int32_t, 24> high_into = table<int32_t, 24>(-1, {{19, 21}, {20, 19}});
  std::array<float, 24> temp_low = table<float, 24>(-kInfinity, {{19, 0.0f}, {21, 100.0f}, {22, 23.0f}});
  std::array<int32_t, 24> low_into = table<int32_t, 24>(-1, {{19, 20}, {21, 19}, {22, 19}});
  std::array<float, 24> flammability = table<float, 24>(0.0f, {{12, 0.07225651f}, {13, 0.30106673f}, {14, 0.07225651f},
      {16, 0.16397771f}, {23, 0.024690088f}});
  std::array<int32_t, 24> burn_ticks = table<int32_t, 24>(0, {{2, 20}, {12, 10}, {13, 40}, {14, 20}, {16, 200}, {23,
      40}});
  std::array<int32_t, 24> burn_into = table<int32_t, 24>(-1, {{2, 3}, {12, 4}, {13, 4}, {14, 4}, {16, 4}, {23, 3}});
  std::array<float, 24> burn_heat = table<float, 24>(0.0f, {{2, 400.0f}, {12, 50.0f}, {13, 313.9f}, {14, 80.0f}, {16,
      523.2f}, {23, 150.0f}});
  std::array<uint8_t, 24> conducts = table<uint8_t, 24>(0, {{17, 1}, {18, 1}, {19, 1}});
  std::array<int32_t, 24> charged_into = table<int32_t, 24>(-1, {{17, 18}});
  std::array<int32_t, 24> max_age = table<int32_t, 24>(0, {{12, 150}, {13, 220}, {14, 80}, {15, 25}});
  std::array<int32_t, 24> age_into = table<int32_t, 24>(-1, {{12, 0}, {13, 15}, {14, 15}, {15, 0}});
  std::array<float, 24> odor = table<float, 24>(0.0f, {{2, 0.3f}, {3, 0.5f}, {7, 0.05f}, {9, 0.2f}, {12, 0.1f}, {13,
      0.05f}, {14, 0.3f}, {15, 0.5f}, {23, 0.1f}});
  std::array<float, 24> water_capacity = table<float, 24>(0.0f, {{6, 0.35f}, {7, 0.7f}, {8, 0.85f}, {13, 0.5f}, {15,
      0.6f}, {16, 0.4f}});
  std::array<uint8_t, 24> water_source = table<uint8_t, 24>(0, {{19, 1}});
  std::array<float, 24> evap_rate = table<float, 24>(0.0f, {{6, 0.006f}, {7, 0.001f}, {8, 0.0005f}, {13, 0.004f}, {15,
      0.004f}, {16, 0.005f}});
  std::array<float, 576> moisture_pair_g = table<float, 576>(0.0f, {{150, 0.04375f}, {151, 0.04375f}, {152, 0.04375f},
      {157, 0.03f}, {159, 0.04375f}, {160, 0.03f}, {174, 0.04375f}, {175, 0.0875f}, {176, 0.07058824f}, {181,
      0.034285713f}, {183, 0.06f}, {184, 0.034285713f}, {198, 0.04375f}, {199, 0.07058824f}, {200, 0.05f}, {205,
      0.028571429f}, {207, 0.044444446f}, {208, 0.028571429f}, {318, 0.03f}, {319, 0.034285713f}, {320, 0.028571429f},
      {325, 0.02f}, {327, 0.026666667f}, {328, 0.02f}, {366, 0.04375f}, {367, 0.06f}, {368, 0.044444446f}, {373,
      0.026666667f}, {375, 0.04f}, {376, 0.026666667f}, {390, 0.03f}, {391, 0.034285713f}, {392, 0.028571429f}, {397,
      0.02f}, {399, 0.026666667f}, {400, 0.02f}});
  std::array<uint8_t, 24> empty = table<uint8_t, 24>(0, {{0, 1}});
  std::array<float, 24> spread_chance = table<float, 24>(0.63212055f, {{9, 0.00019998f}, {23, 0.019801326f}});
  std::array<int32_t, 1152> prod_a = table<int32_t, 1152>(-1, {{134, 21}, {142, 3}, {230, 9}, {292, 11}, {388, 10},
      {912, 0}, {920, 19}, {1108, 4}});
  std::array<int32_t, 1152> prod_b = table<int32_t, 1152>(-1, {{134, 21}, {142, 4}, {230, 19}, {292, 2}, {388, 2}, {912,
      22}, {920, 9}, {1108, 3}});
  std::array<float, 1152> chance = table<float, 1152>(0.0f, {{134, 0.22119921f}, {142, 0.095162585f}, {230,
      0.048770577f}, {292, 0.048770577f}, {388, 0.095162585f}, {912, 0.0016017159f}, {920, 0.048770577f}, {1108,
      0.095162585f}});
  std::array<float, 1152> temp_lo = table<float, 1152>(-kInfinity, {{292, 700.0f}, {388, 500.0f}, {912, 25.0f}});
  std::array<float, 1152> temp_hi = table<float, 1152>(kInfinity, {});
  std::array<int8_t, 1152> charged_req = table<int8_t, 1152>(-1, {});
  std::array<int8_t, 1152> burning_req = table<int8_t, 1152>(-1, {});
  std::array<int32_t, 72> emit_product = table<int32_t, 72>(-1, {{36, 13}, {39, 14}, {42, 12}});
  std::array<int32_t, 72> emit_dir = table<int32_t, 72>(2, {{36, 3}});
  std::array<float, 72> emit_chance = table<float, 72>(0.0f, {{36, 0.041609533f}, {39, 0.022248764f}, {42,
      0.024690088f}});
  std::array<int32_t, 72> emit_need = table<int32_t, 72>(-1, {});
  std::array<int32_t, 72> emit_need_below = table<int32_t, 72>(-1, {{36, 7}});
  std::array<float, 72> emit_min_light = table<float, 72>(0.0f, {{36, 0.5f}, {39, 0.5f}, {42, 0.3f}});
  std::array<float, 72> emit_need_moisture_below = table<float, 72>(0.0f, {{36, 0.1f}, {39, 0.1f}});
  std::array<float, 72> emit_consume_moisture_below = table<float, 72>(0.0f, {{36, 0.07f}, {39, 0.05f}});
  std::array<float, 72> emit_temp_lo = table<float, 72>(-kInfinity, {{36, 5.0f}, {39, 10.0f}, {42, 5.0f}});
  std::array<float, 72> emit_temp_hi = table<float, 72>(kInfinity, {{36, 40.0f}, {39, 35.0f}, {42, 40.0f}});
  std::array<float, 1> tick_s = {0.05f};
  std::array<float, 1> cell_size_m = {0.25f};
  std::array<float, 1> heat_speedup = {488000.0f};
  std::array<float, 1> geo_temp = {30.0f};
  std::array<float, 1> sky_temp = {20.0f};
  std::array<uint8_t, 72> color = {170, 200, 235, 60, 60, 65, 255, 120, 0, 120, 120, 120, 180, 175, 170, 130, 130, 135,
      220, 190, 120, 110, 80, 50, 180, 120, 90, 100, 80, 60, 165, 80, 60, 170, 220, 230, 200, 170, 80, 70, 175, 80, 225,
      80, 70, 95, 75, 55, 145, 105, 65, 165, 170, 180, 195, 200, 215, 40, 100, 220, 180, 225, 255, 220, 230, 240, 210,
      225, 240, 80, 70, 40};
  std::array<float, 24> mass = {0.02f, 78.0f, 0.02f, 0.02f, 12.5f, 42.0f, 25.0f, 18.8f, 21.9f, 25.0f, 31.3f, 39.1f,
      14.0f, 12.5f, 14.1f, 14.1f, 9.4f, 125.0f, 125.0f, 15.6f, 14.3f, 0.02f, 0.02f, 12.5f};
  std::array<float, 24> hardness = table<float, 24>(0.0f, {{1, 100.0f}, {5, 80.0f}, {10, 60.0f}, {11, 30.0f}, {13,
      5.0f}, {14, 10.0f}, {16, 40.0f}, {17, 90.0f}, {18, 90.0f}, {20, 30.0f}});
  std::array<uint8_t, 24> dig_steps = table<uint8_t, 24>(1, {{7, 2}, {8, 3}, {10, 8}, {16, 5}});
  std::array<float, 24> dig_cost = table<float, 24>(0.5f, {{6, 1.0f}, {7, 2.0f}, {8, 2.6666667f}, {9, 2.0f}, {10,
      3.125f}, {16, 3.0f}});
  std::array<uint8_t, 24> edible = table<uint8_t, 24>(0, {{12, 1}, {13, 1}, {14, 1}, {15, 1}});
  std::array<uint8_t, 24> submerges = table<uint8_t, 24>(0, {{19, 1}});
  std::array<float, 24> energy = table<float, 24>(0.0f, {{12, 40.0f}, {13, 20.0f}, {14, 60.0f}, {15, 5.0f}});
  std::array<float, 24> toxicity = table<float, 24>(0.0f, {{3, 0.1f}, {15, 5.0f}, {23, 1.0f}});
  std::array<float, 24> damage = table<float, 24>(0.0f, {{2, 5.0f}, {21, 5.0f}});
  std::array<uint8_t, 24> carryable = table<uint8_t, 24>(0, {{6, 1}, {8, 1}, {10, 1}, {11, 1}, {12, 1}, {14, 1}, {16,
      1}});
};
